#!/usr/bin/env python3
"""Training Coordinator for Cluster-Wide Training Management.

Provides global coordination for training across the Lambda GH200 cluster
to prevent duplicate training and provide visibility into training status.

Features:
- Global training lock per (board_type, num_players) configuration
- Cluster-wide training status visibility via NFS
- Queue management for training requests
- Automatic cleanup of stale training jobs
- Integration with distributed_lock for low-level locking

Architecture Relationship (December 2025):
-----------------------------------------
This module is part of a layered coordination architecture:

1. **TaskCoordinator** (:mod:`app.coordination.task_coordinator`)
   - Canonical for TASK ADMISSION CONTROL
   - Decides how many tasks can run based on limits/resources

2. **OrchestratorRegistry** (:mod:`app.coordination.orchestrator_registry`)
   - Canonical for ROLE-BASED COORDINATION
   - Ensures only one orchestrator per role

3. **TrainingCoordinator** (this module)
   - Specialized facade for TRAINING COORDINATION
   - Adds NFS-based locking for GH200 cluster
   - Delegates to DistributedLock for low-level locking
   - Answers: "Can I start training this (board_type, num_players) config?"

Usage:
    from app.coordination.training_coordinator import (
        TrainingCoordinator,
        request_training_slot,
        training_slot,
    )

    coordinator = TrainingCoordinator()

    # Check if training is available
    if coordinator.can_start_training("square8", 2):
        with training_slot("square8", 2) as slot:
            if slot:
                # Run training
                train_nnue(...)
"""

from __future__ import annotations

import json
import logging
import math
import socket
import sqlite3
import subprocess
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# January 2026: Use core_utils consolidation point
from app.coordination.core_utils import DistributedLock
from app.coordination.event_handler_utils import extract_config_from_path, extract_config_key
from app.coordination.event_utils import parse_config_key

# CoordinatorProtocol support (December 2025 - Phase 14)
from app.coordination.protocols import (
    CoordinatorStatus,
    HealthCheckResult,
    register_coordinator,
    unregister_coordinator,
)
from app.coordination.training_protocol import (
    HAS_DATA_CATALOG,
    HAS_SYNC_FACADE,
    HEARTBEAT_INTERVAL_SECONDS,
    MAX_CONCURRENT_TRAINING_SAME_CONFIG,
    MAX_TOTAL_CONCURRENT_TRAINING,
    NFS_COORDINATION_PATH,
    STALE_CHECK_INTERVAL_SECONDS,
    TRAINING_TIMEOUT_HOURS,
    TrainingJob,
    TrainingProtocolMixin,
    get_data_registry,
    get_sync_facade,
)

# Use centralized regression severity (January 2026 - signal pipeline optimization)
from app.training.regression_detector import RegressionSeverity
from app.utils.paths import DATA_DIR

logger = logging.getLogger(__name__)

# Coordinator registration (December 2025)
# Note: protocols.register_coordinator takes (coordinator), while
# orchestrator_registry.register_coordinator takes (name, coordinator, ...)
# We import the registry version under a different name to avoid shadowing
registry_register: Any
try:
    from app.coordination.orchestrator_registry import (
        register_coordinator as registry_register,
    )
    HAS_COORDINATOR_REGISTRY = True
except ImportError:
    HAS_COORDINATOR_REGISTRY = False
    registry_register = None

# Cluster event integration (December 2025)
# Subscribe to cluster health events for training decisions
DataEventType: Any
EventBus: Any
get_event_bus: Any
try:
    from app.coordination.event_router import DataEventType, EventBus, get_event_bus
    HAS_CLUSTER_EVENTS = True
except ImportError:
    HAS_CLUSTER_EVENTS = False
    DataEventType = None
    EventBus = None
    get_event_bus = None


def _extract_event_payload(event: Any) -> dict[str, Any]:
    """Extract a dict payload from either an event object or a raw dict."""
    if isinstance(event, dict):
        return event
    payload = getattr(event, "payload", None)
    return payload if isinstance(payload, dict) else {}


def _coerce_finite_float(value: Any, default: float | None = 0.0) -> float | None:
    """Coerce a value to a finite float, returning default on None/bool/NaN/Inf."""
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _first_not_none(*values: Any) -> Any:
    """Return the first value that is not None (preserving exact 0 / 0.0)."""
    for value in values:
        if value is not None:
            return value
    return None


LOCAL_COORDINATION_PATH = DATA_DIR / "coordination"

try:
    from app.config.thresholds import SQLITE_BUSY_TIMEOUT_MS, SQLITE_TIMEOUT
except ImportError:
    SQLITE_BUSY_TIMEOUT_MS = 10000
    SQLITE_TIMEOUT = 30




class TrainingCoordinator(TrainingProtocolMixin):
    """Cluster-wide training coordination.

    Uses NFS-backed SQLite for cross-node coordination when available,
    falls back to local SQLite otherwise.
    """

    def __init__(self, use_nfs: bool = True):
        """Initialize the training coordinator.

        Args:
            use_nfs: Whether to try using NFS for cluster-wide coordination
        """
        self._local = threading.local()
        self._use_nfs = use_nfs
        self._db_path = self._get_db_path()
        self._node_name = socket.gethostname()
        self._node_ip = self._get_node_ip()
        self._init_db()

        # Cluster health state (December 2025 - feedback loop integration)
        self._cluster_healthy = True
        self._cluster_capacity = 1.0  # 0.0-1.0, affects training decisions
        self._subscribed = False  # Tracks event subscription state for smoke tests
        self._subscribe_to_cluster_events()

        # CoordinatorProtocol state (December 2025 - Phase 14)
        self._status = CoordinatorStatus.RUNNING
        self._start_time: float = time.time()
        self._errors_count: int = 0
        self._last_error: str = ""
        self._events_processed: int = 0

        # Data sync state (December 2025 - Phase 7.1.1 integration)
        self._pending_training_trigger: bool = False
        self._last_sync_time: float = 0.0
        self._config_sync_times: dict[str, float] = {}

        # January 2, 2026: Lock failure tracking for escalation
        # Tracks consecutive lock failures per config to detect persistent issues
        self._lock_failure_counts: dict[str, int] = {}
        self._lock_failure_escalation_threshold: int = 3  # Escalate after 3 consecutive failures

        # Register with coordinator registries
        # 1. Protocol-level registration (for runtime discovery)
        register_coordinator(self)

        # 2. Orchestrator registry (for lifecycle management, if available)
        if HAS_COORDINATOR_REGISTRY and registry_register is not None:
            registry_register(
                name=self.name,
                coordinator=self,
                health_callback=lambda: self._status == CoordinatorStatus.RUNNING,
                shutdown_callback=self.close,
                metadata={"type": "training", "db_path": str(self._db_path)},
            )

    def _get_db_path(self) -> Path:
        """Determine the best database path."""
        if self._use_nfs and NFS_COORDINATION_PATH.exists():
            db_path = NFS_COORDINATION_PATH / "training_coordination.db"
            try:
                # Test write access
                db_path.parent.mkdir(parents=True, exist_ok=True)
                test_file = db_path.parent / ".write_test"
                test_file.touch()
                test_file.unlink()
                logger.info(f"Using NFS coordination at {db_path}")
                return db_path
            except (OSError, PermissionError) as e:
                logger.warning(f"NFS not writable, using local: {e}")

        # Fallback to local
        local_path = LOCAL_COORDINATION_PATH / "training_coordination.db"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Using local coordination at {local_path}")
        return local_path

    def _get_node_ip(self) -> str:
        """Get the Tailscale IP of this node."""
        try:
            # Try to get Tailscale IP
            result = subprocess.run(
                ["tailscale", "ip", "-4"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    ip = line.strip()
                    if ip:
                        return ip
        except (subprocess.SubprocessError, FileNotFoundError, OSError, subprocess.TimeoutExpired):
            pass

        # Fallback to hostname-based IP
        try:
            return socket.gethostbyname(socket.gethostname())
        except (socket.gaierror, OSError):
            return "127.0.0.1"

    def _get_connection(self) -> sqlite3.Connection:
        """Get thread-local database connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(
                str(self._db_path),
                timeout=float(SQLITE_TIMEOUT),
                check_same_thread=False,
                factory=sqlite3.Connection,
            )
            try:
                conn.row_factory = sqlite3.Row
                conn.execute('PRAGMA journal_mode=WAL')
                conn.execute(f'PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}')
                conn.execute('PRAGMA synchronous=NORMAL')
            except BaseException:
                conn.close()
                raise
            self._local.conn = conn
        return self._local.conn

    def _init_db(self) -> None:
        """Initialize database schema."""
        conn = self._get_connection()
        conn.executescript('''
            -- Active training jobs
            CREATE TABLE IF NOT EXISTS training_jobs (
                job_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                node_name TEXT NOT NULL,
                node_ip TEXT NOT NULL,
                pid INTEGER NOT NULL,
                started_at REAL NOT NULL,
                last_heartbeat REAL NOT NULL,
                status TEXT DEFAULT 'running',
                model_version TEXT DEFAULT '',
                epochs_completed INTEGER DEFAULT 0,
                best_val_loss REAL DEFAULT 999999,
                before_elo REAL DEFAULT 0,  -- Jan 6, 2026: P2 - Elo at training start
                current_elo REAL DEFAULT 0,
                metadata TEXT DEFAULT '{}'
            );

            -- Unique constraint: only one active training per config
            CREATE UNIQUE INDEX IF NOT EXISTS idx_training_jobs_config
                ON training_jobs(board_type, num_players)
                WHERE status = 'running';

            -- Index for cleanup queries
            CREATE INDEX IF NOT EXISTS idx_training_jobs_status
                ON training_jobs(status, last_heartbeat);

            -- Training history for analytics
            CREATE TABLE IF NOT EXISTS training_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                node_name TEXT NOT NULL,
                started_at REAL NOT NULL,
                completed_at REAL,
                status TEXT NOT NULL,
                final_val_loss REAL,
                before_elo REAL,  -- Jan 6, 2026: P2 - Elo before training started
                final_elo REAL,
                epochs_completed INTEGER,
                metadata TEXT DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_training_history_config
                ON training_history(board_type, num_players, completed_at DESC);

            -- Training queue for pending requests
            CREATE TABLE IF NOT EXISTS training_queue (
                queue_id INTEGER PRIMARY KEY AUTOINCREMENT,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                requester_node TEXT NOT NULL,
                requested_at REAL NOT NULL,
                priority INTEGER DEFAULT 0,
                metadata TEXT DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_training_queue_priority
                ON training_queue(board_type, num_players, priority DESC, requested_at);
        ''')

        # Jan 6, 2026: P2 - Migration to add before_elo column to existing databases
        try:
            # Check if before_elo exists in training_jobs
            cursor = conn.execute("PRAGMA table_info(training_jobs)")
            columns = {row[1] for row in cursor.fetchall()}
            if 'before_elo' not in columns:
                conn.execute("ALTER TABLE training_jobs ADD COLUMN before_elo REAL DEFAULT 0")
                logger.info("[TrainingCoordinator] Added before_elo column to training_jobs")

            # Check if before_elo exists in training_history
            cursor = conn.execute("PRAGMA table_info(training_history)")
            columns = {row[1] for row in cursor.fetchall()}
            if 'before_elo' not in columns:
                conn.execute("ALTER TABLE training_history ADD COLUMN before_elo REAL")
                logger.info("[TrainingCoordinator] Added before_elo column to training_history")
        except sqlite3.OperationalError as e:
            logger.debug(f"[TrainingCoordinator] Migration check: {e}")

        conn.commit()

    def _subscribe_to_cluster_events(self) -> None:
        """Subscribe to cluster health events for training decisions.

        December 2025: Closes the cluster→training feedback loop.
        Training decisions now react to cluster health events and regressions.
        """
        if not HAS_CLUSTER_EVENTS or get_event_bus is None:
            logger.debug("[TrainingCoordinator] Cluster events unavailable, skipping subscriptions")
            return

        try:
            bus = get_event_bus()
            if bus is None:
                return

            # Subscribe to cluster health events
            bus.subscribe(DataEventType.P2P_CLUSTER_HEALTHY, self._on_cluster_healthy)
            bus.subscribe(DataEventType.P2P_CLUSTER_UNHEALTHY, self._on_cluster_unhealthy)
            bus.subscribe(DataEventType.CLUSTER_CAPACITY_CHANGED, self._on_capacity_changed)
            bus.subscribe(DataEventType.NODE_RECOVERED, self._on_node_recovered)
            bus.subscribe(DataEventType.NODE_UNHEALTHY, self._on_node_unhealthy)

            # Subscribe to regression events (December 2025 - feedback loop strengthening)
            bus.subscribe(DataEventType.REGRESSION_DETECTED, self._on_regression_detected)
            bus.subscribe(DataEventType.REGRESSION_CRITICAL, self._on_regression_critical)
            bus.subscribe(DataEventType.REGRESSION_CLEARED, self._on_regression_cleared)

            # P0.4 Dec 2025: Subscribe to rollback events (closes rollback feedback loop)
            bus.subscribe(DataEventType.TRAINING_ROLLBACK_NEEDED, self._on_training_rollback_needed)
            bus.subscribe(DataEventType.PROMOTION_ROLLED_BACK, self._on_promotion_rolled_back)

            # Subscribe to quality events (December 2025 - real-time quality feedback)
            bus.subscribe(DataEventType.LOW_QUALITY_DATA_WARNING, self._on_low_quality_warning)
            bus.subscribe(DataEventType.TRAINING_BLOCKED_BY_QUALITY, self._on_training_blocked_by_quality)

            # Subscribe to data sync events (December 2025 - Phase 7.1.1 integration)
            bus.subscribe(DataEventType.DATA_SYNC_COMPLETED, self._on_data_sync_completed)

            # Dec 27, 2025: Subscribe to pipeline events for training triggers
            # NEW_GAMES_AVAILABLE - trigger training when fresh games arrive
            if hasattr(DataEventType, 'NEW_GAMES_AVAILABLE'):
                bus.subscribe(DataEventType.NEW_GAMES_AVAILABLE, self._on_new_games_available)

            # MODEL_PROMOTED - update training decisions based on promotions
            if hasattr(DataEventType, 'MODEL_PROMOTED'):
                bus.subscribe(DataEventType.MODEL_PROMOTED, self._on_model_promoted)

            # Dec 2025: Subscribe to adaptive params for real-time training adjustments
            if hasattr(DataEventType, 'ADAPTIVE_PARAMS_CHANGED'):
                bus.subscribe(DataEventType.ADAPTIVE_PARAMS_CHANGED, self._on_adaptive_params_changed)

            logger.info("[TrainingCoordinator] Subscribed to cluster health, regression, rollback, quality, sync, pipeline, and adaptive params events")
        except (AttributeError, RuntimeError, TypeError, ValueError) as e:
            logger.warning(f"[TrainingCoordinator] Failed to subscribe to cluster events: {e}")
        finally:
            # December 27, 2025: Always set _subscribed = True in finally block
            # This ensures cleanup runs even if subscription partially fails
            self._subscribed = True

    def _on_cluster_healthy(self, event: Any) -> None:
        """Handle cluster healthy event - resume paused training.

        Phase 8 (December 2025): Made actionable - resumes paused training jobs.
        When cluster becomes healthy again, we:
        1. Enable new training requests (via _cluster_healthy flag)
        2. Resume any training jobs paused due to cluster health
        3. Emit TRAINING_RESUMED event for monitoring
        """
        was_unhealthy = not self._cluster_healthy
        self._cluster_healthy = True
        logger.info("[TrainingCoordinator] Cluster is healthy - training enabled")

        # Phase 8: Resume any paused training jobs
        if was_unhealthy:
            # Get paused jobs (resume all paused jobs when cluster becomes healthy)
            conn = self._get_connection()
            cursor = conn.execute(
                '''SELECT job_id, board_type, num_players FROM training_jobs
                   WHERE status = 'paused'
                   ORDER BY started_at'''
            )
            paused_jobs = cursor.fetchall()

            resumed_count = 0
            for row in paused_jobs:
                config_key = f"{row['board_type']}_{row['num_players']}p"
                if self._resume_training_for_config(config_key):
                    resumed_count += 1

            if resumed_count > 0:
                logger.info(
                    f"[TrainingCoordinator] Resumed {resumed_count} training jobs after cluster recovery"
                )

                # Emit event for monitoring
                self._emit_via_router(
                    "TRAINING_RESUMED",
                    {
                        "reason": "cluster_healthy",
                        "resumed_count": resumed_count,
                        "timestamp": time.time(),
                    },
                )

    def _on_cluster_unhealthy(self, event: Any) -> None:
        """Handle cluster unhealthy event - pause existing training.

        Phase 8 (December 2025): Made actionable - now actually pauses training.
        When cluster becomes unhealthy, we:
        1. Block new training requests (via _cluster_healthy flag)
        2. Pause all active training jobs
        3. Emit TRAINING_PAUSED event for monitoring
        """
        was_healthy = self._cluster_healthy
        self._cluster_healthy = False
        logger.warning("[TrainingCoordinator] Cluster is unhealthy - pausing training")

        # Get reason from event
        payload = _extract_event_payload(event)
        reason = payload.get('reason', 'cluster_unhealthy')
        healthy_nodes = payload.get('healthy_nodes', [])

        # Phase 8: Actually pause all active training
        if was_healthy:  # Only act on state transition
            active_jobs = self.get_active_jobs()
            paused_count = 0

            for job in active_jobs:
                config_key = f"{job.board_type}_{job.num_players}p"
                if self._pause_training_for_config(config_key, reason=reason):
                    paused_count += 1

            if paused_count > 0:
                logger.warning(
                    f"[TrainingCoordinator] Paused {paused_count} training jobs due to cluster health"
                )

                # Emit event for monitoring/dashboards
                self._emit_via_router(
                    "TRAINING_PAUSED",
                    {
                        "reason": reason,
                        "paused_count": paused_count,
                        "healthy_nodes": healthy_nodes,
                        "timestamp": time.time(),
                    },
                )

    def _on_capacity_changed(self, event: Any) -> None:
        """Handle capacity change event - adjust training intensity."""
        payload = _extract_event_payload(event)
        if not payload:
            return
        new_capacity = _coerce_finite_float(payload.get("capacity"), default=None)
        if new_capacity is None:
            return
        old_capacity = self._cluster_capacity
        self._cluster_capacity = max(0.0, min(1.0, new_capacity))
        logger.info(
            f"[TrainingCoordinator] Cluster capacity changed: "
            f"{old_capacity:.1%} → {self._cluster_capacity:.1%}"
        )

    def _on_node_recovered(self, event: Any) -> None:
        """Handle node recovery - resume training if safe.

        Phase 8 (December 2025): Made actionable - resumes paused training.
        """
        payload = _extract_event_payload(event)
        node_id = payload.get('node_id', 'unknown')

        logger.info(f"[TrainingCoordinator] Node recovered: {node_id}")

        # Check if we now have enough healthy nodes to resume
        if not self._cluster_healthy:
            # The cluster will emit P2P_CLUSTER_HEALTHY if quorum restored.
            # We don't auto-resume here - wait for the healthy event.
            logger.info(
                f"[TrainingCoordinator] Node {node_id} recovered but cluster still unhealthy. "
                f"Waiting for cluster health event to resume training."
            )

    def _on_node_unhealthy(self, event: Any) -> None:
        """Handle node unhealthy - reduce training capacity.

        Phase 8 (December 2025): Made actionable - actually reduces capacity.
        When a node becomes unhealthy, we reduce capacity proportionally.
        """
        payload = _extract_event_payload(event)
        node_id = payload.get('node_id', 'unknown')
        total_nodes = _coerce_finite_float(payload.get("total_nodes", 10), default=None)
        raw_healthy = payload.get("healthy_nodes")
        if raw_healthy is None and "healthy_nodes" not in payload and total_nodes is not None:
            healthy_nodes: float | None = total_nodes - 1.0
        else:
            healthy_nodes = _coerce_finite_float(raw_healthy, default=None)

        logger.warning(f"[TrainingCoordinator] Node unhealthy: {node_id}")

        # Calculate new capacity based on remaining healthy nodes
        if total_nodes is not None and healthy_nodes is not None and total_nodes > 0:
            new_capacity = healthy_nodes / total_nodes
            old_capacity = self._cluster_capacity
            self._cluster_capacity = max(0.3, min(1.0, new_capacity))  # Don't go below 30%

            if abs(new_capacity - old_capacity) > 0.1:
                logger.warning(
                    f"[TrainingCoordinator] Capacity reduced due to node failure: "
                    f"{old_capacity:.1%} → {self._cluster_capacity:.1%}"
                )

    def _on_regression_detected(self, event: Any) -> None:
        """Handle REGRESSION_DETECTED event - pause training and rollback if severe.

        December 2025: Closes the feedback loop from model evaluation.
        When a model regresses (Elo drops), we take action based on severity.

        Behavior:
        - Elo drop < 30: Log warning, continue training
        - Elo drop 30-50: Reduce cluster capacity for this config
        - Elo drop > 50: Pause training AND trigger model rollback (Dec 2025 fix)
        """
        payload = _extract_event_payload(event)

        config_key = extract_config_key(payload)
        model_id = payload.get("model_id", "") or ""
        elo_drop = _coerce_finite_float(payload.get("elo_drop"), default=0.0) or 0.0
        current_elo = _coerce_finite_float(payload.get("current_elo"), default=0.0) or 0.0
        previous_elo = _coerce_finite_float(payload.get("previous_elo"), default=0.0) or 0.0

        if not config_key and model_id:
            # Try to extract from model_id (format: "{board}_{n}p_...")
            config_key = extract_config_from_path(model_id) or ""

        if not config_key:
            logger.debug("[TrainingCoordinator] REGRESSION_DETECTED without config_key, ignoring")
            return

        self._events_processed += 1

        # January 2026: Use severity from RegressionDetector instead of raw elo_drop thresholds
        # Normalize enum or case-insensitive string severity so "CRITICAL"/"SEVERE" are honored.
        raw_severity = payload.get("severity", "minor")
        if isinstance(raw_severity, RegressionSeverity):
            severity = raw_severity
        else:
            severity_str = str(raw_severity).strip().lower() if raw_severity is not None else "minor"
            try:
                severity = RegressionSeverity(severity_str)
            except ValueError:
                # Fallback to minor if unknown severity
                severity = RegressionSeverity.MINOR

        if severity == RegressionSeverity.MINOR:
            # Minor regression - just log
            logger.info(
                f"[TrainingCoordinator] Minor regression for {config_key}: "
                f"{previous_elo:.0f} → {current_elo:.0f} (drop: {elo_drop:.0f})"
            )
        elif severity == RegressionSeverity.MODERATE:
            # Moderate regression - reduce capacity
            old_capacity = self._cluster_capacity
            self._cluster_capacity = max(0.5, self._cluster_capacity * 0.8)
            logger.warning(
                f"[TrainingCoordinator] Moderate regression for {config_key}: "
                f"Elo drop {elo_drop:.0f}, reducing capacity {old_capacity:.1%} → {self._cluster_capacity:.1%}"
            )
            # Emit capacity change event - parse using canonical utility
            parsed_cfg = parse_config_key(config_key)
            self._emit_training_event(
                "capacity_reduced",
                job_id="",
                board_type=parsed_cfg.board_type if parsed_cfg else config_key,
                num_players=parsed_cfg.num_players if parsed_cfg else 2,
                reason="regression_detected",
                elo_drop=elo_drop,
            )
        elif severity in (RegressionSeverity.SEVERE, RegressionSeverity.CRITICAL):
            # Severe/Critical regression - pause training and rollback model
            logger.error(
                f"[TrainingCoordinator] {severity.name} regression for {config_key}: "
                f"Elo drop {elo_drop:.0f}, pausing training and triggering rollback"
            )
            self._pause_training_for_config(config_key, reason=f"{severity.value}_regression_elo_drop_{elo_drop:.0f}")

            # Trigger rollback for severe/critical regressions
            if model_id:
                self._trigger_model_rollback(config_key, model_id, elo_drop, payload)
            else:
                logger.warning(
                    f"[TrainingCoordinator] Cannot rollback {config_key}: no model_id in event"
                )

    def _on_regression_critical(self, event: Any) -> None:
        """Handle REGRESSION_CRITICAL event - immediately pause training.

        December 2025: Critical regressions require immediate action.
        This may indicate a corrupted model or training bug.
        """
        payload = _extract_event_payload(event)

        config_key = extract_config_key(payload)
        model_id = payload.get("model_id", "") or ""
        elo_drop = _coerce_finite_float(payload.get("elo_drop"), default=0.0) or 0.0

        if not config_key and model_id:
            config_key = extract_config_from_path(model_id) or ""

        if not config_key:
            logger.error("[TrainingCoordinator] REGRESSION_CRITICAL without config_key")
            return

        self._events_processed += 1
        self._errors_count += 1
        self._last_error = f"Critical regression: {config_key} dropped {elo_drop:.0f} Elo"

        logger.critical(
            f"[TrainingCoordinator] CRITICAL regression for {config_key}: "
            f"Elo drop {elo_drop:.0f}, halting all training for this config"
        )

        self._pause_training_for_config(config_key, reason=f"critical_regression_elo_drop_{elo_drop:.0f}")

        # Emit training paused event
        self._emit_via_router(
            "TRAINING_PAUSED",
            {
                "config_key": config_key,
                "reason": "critical_regression",
                "elo_drop": elo_drop,
                "timestamp": time.time(),
            },
        )

        # P1.3 (Dec 2025): Trigger actual model rollback via RollbackManager
        # This closes the loop: REGRESSION_CRITICAL → pause + rollback
        if model_id:
            self._trigger_model_rollback(config_key, model_id, elo_drop, payload)
        else:
            logger.warning(
                f"[TrainingCoordinator] Cannot rollback {config_key}: no model_id in critical regression event"
            )

    def _on_regression_cleared(self, event: Any) -> None:
        """Handle REGRESSION_CLEARED event - resume training after recovery.

        Dec 2025: Critical handler for regression recovery feedback loop.
        When a model recovers from regression (Elo restored), we:
        1. Resume training for the config
        2. Restore normal cluster capacity
        3. Log recovery for monitoring
        """
        payload = _extract_event_payload(event)

        config_key = extract_config_key(payload)
        model_id = payload.get("model_id", "") or ""
        elo_recovered = _coerce_finite_float(payload.get("elo_recovered"), default=0.0) or 0.0

        if not config_key and model_id:
            config_key = extract_config_from_path(model_id) or ""

        if not config_key:
            logger.warning("[TrainingCoordinator] REGRESSION_CLEARED without config_key")
            return

        self._events_processed += 1

        logger.info(
            f"[TrainingCoordinator] Regression cleared for {config_key}: "
            f"Elo recovered {elo_recovered:.0f}, resuming training"
        )

        # Resume training if it was paused
        self._resume_training_for_config(config_key)

        # Emit training resumed event
        self._emit_via_router(
            "TRAINING_RESUMED",
            {
                "config_key": config_key,
                "reason": "regression_cleared",
                "elo_recovered": elo_recovered,
                "timestamp": time.time(),
            },
        )

    def _trigger_model_rollback(
        self, config_key: str, model_id: str, elo_drop: float, payload: dict[str, Any]
    ) -> None:
        """Trigger model rollback via RollbackManager (P1.3).

        Called when REGRESSION_CRITICAL is received to actually rollback
        the model to a previous known-good checkpoint.
        """
        try:
            from app.training.rollback_manager import event_details, get_rollback_manager

            manager = get_rollback_manager()
            if manager is None:
                logger.warning("[TrainingCoordinator] RollbackManager not available")
                return

            # Trigger rollback
            result = manager.rollback(
                model_id=model_id,
                reason=f"Critical regression: {config_key} dropped {elo_drop:.0f} Elo",
                **event_details(payload),
            )

            if result and result.success:
                logger.info(
                    f"[TrainingCoordinator] Successfully rolled back {model_id} "
                    f"to checkpoint {result.rolled_back_to}"
                )
                # Emit rollback complete event
                self._emit_via_router(
                    "MODEL_ROLLBACK_COMPLETE",
                    {
                        "config_key": config_key,
                        "model_id": model_id,
                        "rolled_back_to": result.rolled_back_to,
                        "reason": "critical_regression",
                        "elo_drop": elo_drop,
                    },
                )
            elif result and result.skipped is True:  # The reason is in the log already
                return
            else:
                logger.warning(
                    f"[TrainingCoordinator] Rollback failed for {model_id}: "
                    f"{result.error if result else 'No result'}"
                )

        except ImportError:
            logger.debug("[TrainingCoordinator] RollbackManager not available for import")
        except (AttributeError, TypeError, ValueError) as e:
            # Dec 29, 2025: Narrowed from bare Exception
            # - AttributeError: RollbackManager missing required methods
            # - TypeError: rollback() called with wrong argument types
            # - ValueError: Invalid model_id format
            logger.error(f"[TrainingCoordinator] Invalid rollback parameters: {e}")
        except (RuntimeError, OSError) as e:
            # Runtime/system errors during rollback execution
            logger.error(f"[TrainingCoordinator] Rollback execution failed: {e}")

    def _on_training_rollback_needed(self, event: Any) -> None:
        """Handle TRAINING_ROLLBACK_NEEDED event - execute model rollback (P0.4).

        P0.4 Dec 2025: Closes the rollback feedback loop.
        When TRAINING_ROLLBACK_NEEDED is emitted (e.g., from gauntlet failure),
        this handler actually executes the rollback.

        Args:
            event: TRAINING_ROLLBACK_NEEDED event with payload:
                - model_id: Model to rollback
                - config_key: Config identifier
                - reason: Reason for rollback
                - version, timestamp: Needed for a rollback, see event_details()
        """
        payload = _extract_event_payload(event)
        if not payload:
            logger.warning("[TrainingCoordinator] TRAINING_ROLLBACK_NEEDED without payload")
            return

        model_id = payload.get("model_id", "")
        config_key = extract_config_key(payload)
        reason = payload.get("reason", "unknown")

        if not model_id:
            logger.error("[TrainingCoordinator] TRAINING_ROLLBACK_NEEDED without model_id")
            return

        self._events_processed += 1

        logger.info(
            f"[TrainingCoordinator] TRAINING_ROLLBACK_NEEDED for {model_id}: {reason}"
        )

        # Pause training for this config first
        if config_key:
            self._pause_training_for_config(config_key, reason=f"rollback_{reason}")

        # Execute the rollback
        try:
            from app.training.rollback_manager import event_details, get_rollback_manager

            manager = get_rollback_manager()
            if manager is None:
                logger.warning("[TrainingCoordinator] RollbackManager not available")
                return

            result = manager.rollback(
                model_id=model_id,
                reason=reason,
                **event_details(payload),
            )

            if result and result.success:
                logger.info(
                    f"[TrainingCoordinator] Rollback complete: {model_id} → {result.rolled_back_to}"
                )
                # Emit completion event
                self._emit_via_router(
                    "TRAINING_ROLLBACK_COMPLETED",
                    {
                        "model_id": model_id,
                        "config_key": config_key,
                        "rolled_back_to": result.rolled_back_to,
                        "reason": reason,
                    },
                )
            elif result and result.skipped is True:  # The reason is in the log already
                return
            else:
                logger.error(
                    f"[TrainingCoordinator] Rollback failed for {model_id}: "
                    f"{result.error if result else 'No result'}"
                )
                self._errors_count += 1
                self._last_error = f"Rollback failed: {model_id}"

        except ImportError:
            logger.debug("[TrainingCoordinator] RollbackManager not available")
        except Exception as e:  # noqa: BLE001
            logger.error(f"[TrainingCoordinator] Error executing rollback: {e}")
            self._errors_count += 1

    def _on_promotion_rolled_back(self, event: Any) -> None:
        """Handle PROMOTION_ROLLED_BACK event - pause training after rollback (December 2025).

        This closes the automatic regression→rollback→pause loop:
        1. REGRESSION_DETECTED emitted (regression_detector.py)
        2. AutoRollbackHandler triggers rollback (rollback_manager.py)
        3. PROMOTION_ROLLED_BACK emitted (rollback_manager.py)
        4. TrainingCoordinator pauses training (this handler)

        Args:
            event: PROMOTION_ROLLED_BACK event with payload:
                - model_id: Model that was rolled back
                - config_key: Config identifier (e.g., "hex8_2p")
                - from_version: Version rolled back from
                - to_version: Version rolled back to
                - reason: Reason for rollback
                - triggered_by: What triggered the rollback
        """
        payload = _extract_event_payload(event)
        if not payload:
            logger.warning("[TrainingCoordinator] PROMOTION_ROLLED_BACK without payload")
            return

        model_id = payload.get("model_id", "")
        config_key = extract_config_key(payload)
        from_version = payload.get("from_version", "")
        to_version = payload.get("to_version", "")
        reason = payload.get("reason", "unknown")
        triggered_by = payload.get("triggered_by", "unknown")

        if not config_key:
            # Try to extract from model_id using utility (Dec 30, 2025)
            config_key = extract_config_from_path(model_id) or ""

        if not config_key:
            logger.warning("[TrainingCoordinator] PROMOTION_ROLLED_BACK without config_key")
            return

        self._events_processed += 1

        logger.warning(
            f"[TrainingCoordinator] Model rollback completed for {config_key}: "
            f"v{from_version} → v{to_version} (reason: {reason}, triggered_by: {triggered_by})"
        )

        # Pause training for this config to prevent training on the rolled-back model
        paused = self._pause_training_for_config(
            config_key,
            reason=f"auto_rollback_{triggered_by}_{reason}"
        )

        if paused:
            logger.info(
                f"[TrainingCoordinator] Training paused for {config_key} after rollback"
            )
            # Emit TRAINING_PAUSED event for monitoring
            self._emit_via_router(
                "TRAINING_PAUSED",
                {
                    "config_key": config_key,
                    "reason": f"auto_rollback_{triggered_by}",
                    "from_version": from_version,
                    "to_version": to_version,
                    "timestamp": time.time(),
                },
            )
        else:
            logger.debug(
                f"[TrainingCoordinator] No active training to pause for {config_key}"
            )

    def _pause_training_for_config(self, config_key: str, reason: str) -> bool:
        """Pause training for a specific config.

        Marks any active training job for this config as paused and prevents
        new training from starting until the pause is cleared.

        Args:
            config_key: Config identifier (e.g., "hex8_2p")
            reason: Reason for pausing

        Returns:
            True if training was paused, False if no active training
        """
        # Parse config_key
        parsed = parse_config_key(config_key)
        if not parsed:
            logger.warning(f"[TrainingCoordinator] Invalid config_key format: {config_key}")
            return False

        board_type = parsed.board_type
        num_players = parsed.num_players

        # Check for active training job
        job = self.get_job(board_type, num_players)
        if not job:
            logger.info(f"[TrainingCoordinator] No active training for {config_key} to pause")
            return False

        # Mark job as paused in database
        conn = self._get_connection()
        with conn:
            conn.execute(
                '''UPDATE training_jobs
                   SET status = 'paused', metadata = json_set(metadata, '$.pause_reason', ?)
                   WHERE job_id = ? AND status = 'running' ''',
                (reason, job.job_id)
            )

        logger.warning(
            f"[TrainingCoordinator] Paused training job {job.job_id} for {config_key}: {reason}"
        )

        return True

    def _resume_training_for_config(self, config_key: str) -> bool:
        """Resume training for a paused config.

        Dec 2025: Complements _pause_training_for_config for regression recovery.
        Removes training pause and allows new training to start again.

        Args:
            config_key: Config identifier (e.g., "hex8_2p")

        Returns:
            True if successfully resumed, False if not paused
        """
        # Parse config_key using canonical utility
        parsed = parse_config_key(config_key)
        if not parsed:
            logger.warning(f"[TrainingCoordinator] Invalid config_key format: {config_key}")
            return False
        board_type = parsed.board_type
        num_players = parsed.num_players

        # Query paused jobs directly (get_job only returns status='running')
        conn = self._get_connection()
        cursor = conn.execute(
            """SELECT job_id FROM training_jobs
               WHERE board_type = ? AND num_players = ? AND status = 'paused'
               ORDER BY started_at DESC
               LIMIT 1""",
            (board_type, num_players),
        )
        row = cursor.fetchone()
        if not row:
            logger.debug(f"[TrainingCoordinator] No paused training for {config_key} to resume")
            return False

        job_id = row["job_id"]
        # Mark job as running again
        with conn:
            update_cursor = conn.execute(
                """UPDATE training_jobs
                   SET status = 'running', metadata = json_set(metadata, '$.resumed_at', ?)
                   WHERE job_id = ? AND status = 'paused' """,
                (time.time(), job_id),
            )
        if update_cursor.rowcount <= 0:
            return False

        logger.info(
            f"[TrainingCoordinator] Resumed training job {job_id} for {config_key}"
        )

        return True

    def _on_low_quality_warning(self, event: Any) -> None:
        """Handle LOW_QUALITY_DATA_WARNING event - reduce training intensity.

        December 2025: Real-time quality feedback loop.
        When data quality drops, we reduce training intensity rather than
        continuing to train on low-quality data.

        Actions:
        - Log warning with quality details
        - Reduce cluster capacity allocation
        - Emit event for monitoring
        """
        payload = _extract_event_payload(event)

        config_key = extract_config_key(payload)
        quality_score = _coerce_finite_float(payload.get("quality_score"), default=0.0) or 0.0
        threshold = _coerce_finite_float(payload.get("threshold"), default=0.0) or 0.0
        reason = payload.get("reason", "unknown")

        self._events_processed += 1

        logger.warning(
            f"[TrainingCoordinator] Low quality data warning for {config_key}: "
            f"score={quality_score:.2f} (threshold={threshold:.2f}), reason={reason}"
        )

        # Reduce capacity for configs with quality issues
        old_capacity = self._cluster_capacity
        self._cluster_capacity = max(0.3, self._cluster_capacity * 0.7)

        if old_capacity != self._cluster_capacity:
            logger.info(
                f"[TrainingCoordinator] Reduced capacity due to quality warning: "
                f"{old_capacity:.1%} → {self._cluster_capacity:.1%}"
            )

            # Parse config_key using canonical utility
            parsed = parse_config_key(config_key)
            board_type = parsed.board_type if parsed else config_key
            num_players = parsed.num_players if parsed else 2

            self._emit_training_event(
                "capacity_reduced",
                job_id="",
                board_type=board_type,
                num_players=num_players,
                reason="low_quality_data",
                quality_score=quality_score,
            )

    def _on_training_blocked_by_quality(self, event: Any) -> None:
        """Handle TRAINING_BLOCKED_BY_QUALITY event - halt training for this config.

        December 2025: Critical quality gating.
        When quality gate blocks training, we must halt any active training
        for this config and prevent new training until quality improves.
        """
        payload = _extract_event_payload(event)

        config_key = extract_config_key(payload)
        quality_score = _coerce_finite_float(payload.get("quality_score"), default=0.0) or 0.0
        reason = payload.get("reason", "Quality gate blocked")

        if not config_key:
            logger.debug("[TrainingCoordinator] TRAINING_BLOCKED_BY_QUALITY without config_key")
            return

        self._events_processed += 1
        self._errors_count += 1
        self._last_error = f"Quality gate blocked for {config_key}: {quality_score:.2f}"

        logger.error(
            f"[TrainingCoordinator] Training blocked by quality for {config_key}: "
            f"score={quality_score:.2f}, reason={reason}"
        )

        # Pause training for this config
        paused = self._pause_training_for_config(
            config_key,
            reason=f"quality_gate_blocked_score_{quality_score:.2f}"
        )

        # Emit event for monitoring
        self._emit_via_router(
            "TRAINING_HALTED",
            {
                "config_key": config_key,
                "reason": "quality_gate_blocked",
                "quality_score": quality_score,
                "timestamp": time.time(),
            },
        )

        # Phase 21.2 (December 2025): Accelerate selfplay to recover from quality block
        # When quality gates block training, we need MORE diverse training data
        self._emit_selfplay_acceleration_for_quality(config_key, quality_score)

        if paused:
            logger.warning(
                f"[TrainingCoordinator] Halted training for {config_key} due to quality gate"
            )

    def _emit_selfplay_acceleration_for_quality(
        self, config_key: str, quality_score: float
    ) -> None:
        """Emit SELFPLAY_TARGET_UPDATED to accelerate data generation on quality block.

        Phase 21.2 (December 2025): When quality gates block training, we need
        more diverse training data to recover. This closes the feedback loop:
        TRAINING_BLOCKED_BY_QUALITY → SELFPLAY_TARGET_UPDATED → more data → better quality

        The boost factor is inversely proportional to quality score:
        - quality < 0.3: 2.0x boost (severe quality issues)
        - quality < 0.5: 1.75x boost (moderate issues)
        - quality < 0.7: 1.5x boost (minor issues)
        """
        try:
            from app.coordination.event_router import emit_selfplay_target_updated
            from app.core.async_context import safe_create_task

            # Calculate boost based on how bad quality is
            if quality_score < 0.3:
                boost_factor = 2.0
            elif quality_score < 0.5:
                boost_factor = 1.75
            else:
                boost_factor = 1.5

            # Get current target or use default
            current_target = getattr(self, '_selfplay_targets', {}).get(config_key, 1000)
            new_target = int(current_target * boost_factor)

            logger.info(
                f"[TrainingCoordinator] Accelerating selfplay for quality recovery: "
                f"{config_key} target={new_target} (boost={boost_factor}x, quality={quality_score:.2f})"
            )

            safe_create_task(
                emit_selfplay_target_updated(
                    config_key=config_key,
                    target_games=new_target,
                    reason="quality_gate_blocked",
                    priority=1,  # High priority for quality recovery
                    source="training_coordinator.py",
                    exploration_boost=boost_factor,
                    recovery_mode=True,
                ),
                name=f"training_coordinator_quality_boost_{config_key}",
            )

        except ImportError:
            logger.debug("[TrainingCoordinator] data_events not available, skipping selfplay acceleration")
        except (AttributeError, RuntimeError, TypeError, ValueError) as e:
            logger.warning(f"[TrainingCoordinator] Failed to emit selfplay acceleration: {e}")

    def _on_data_sync_completed(self, event: Any) -> None:
        """Handle DATA_SYNC_COMPLETED event - mark fresh data available.

        December 2025 Phase 7.1.1: Closes the P2P sync → training feedback loop.
        When fresh selfplay data arrives from sync, we:
        1. Mark fresh data available for the relevant config
        2. Signal pending training triggers that data is ready
        3. Log for monitoring and debugging

        This enables training to react to fresh data instead of polling.
        """
        payload = _extract_event_payload(event)

        sync_type = payload.get("sync_type", "unknown")
        data_type = payload.get("data_type", "")
        config_key = extract_config_key(payload)
        duration_seconds = _coerce_finite_float(payload.get("duration_seconds"), default=0.0) or 0.0
        file_count = payload.get("file_count", 0)

        self._events_processed += 1

        # Only act on selfplay data syncs
        if sync_type in ("training_sync", "selfplay") or data_type == "selfplay":
            logger.info(
                f"[TrainingCoordinator] Fresh data synced: type={sync_type}, "
                f"config={config_key or 'all'}, files={file_count}, "
                f"duration={duration_seconds:.1f}s"
            )

            # Mark that we have pending training data
            self._pending_training_trigger = True
            self._last_sync_time = time.time()

            # Store per-config sync info if available
            if config_key:
                self._config_sync_times[config_key] = time.time()
        else:
            logger.debug(
                f"[TrainingCoordinator] Ignoring non-selfplay sync: type={sync_type}"
            )

    def _on_new_games_available(self, event: Any) -> None:
        """Handle NEW_GAMES_AVAILABLE event - mark training data ready.

        Dec 27, 2025: Closes the selfplay → training feedback loop.
        When new games are available from selfplay, we:
        1. Mark pending training trigger for the config
        2. Log for monitoring
        3. Update per-config timestamps

        This allows training to be triggered by fresh game data rather than
        polling or fixed schedules.
        """
        payload = _extract_event_payload(event)

        config_key = extract_config_key(payload)
        game_count = payload.get("game_count", 0)
        source = payload.get("source", "unknown")

        self._events_processed += 1

        logger.info(
            f"[TrainingCoordinator] New games available: config={config_key or 'unknown'}, "
            f"games={game_count}, source={source}"
        )

        # Mark pending training trigger
        self._pending_training_trigger = True

        # Store per-config info
        if config_key:
            self._config_sync_times[config_key] = time.time()

    def _on_model_promoted(self, event: Any) -> None:
        """Handle MODEL_PROMOTED event - update training decisions.

        Dec 27, 2025: Reacts to model promotions to update training state.
        When a new model is promoted:
        1. Clear any regression flags for that config
        2. Update internal state about canonical model
        3. Log for monitoring

        This helps coordinate training decisions after successful promotions.
        """
        payload = _extract_event_payload(event)

        model_id = payload.get("model_id", "")
        config_key = extract_config_key(payload)
        elo_gain = _coerce_finite_float(payload.get("elo_gain"), default=0.0) or 0.0
        promotion_type = payload.get("promotion_type", "standard")

        self._events_processed += 1

        logger.info(
            f"[TrainingCoordinator] Model promoted: model={model_id}, "
            f"config={config_key or 'unknown'}, elo_gain={elo_gain:+.1f}, "
            f"type={promotion_type}"
        )

        # Clear any regression state for this config since we have a new good model
        if config_key and config_key in getattr(self, '_regression_configs', set()):
            self._regression_configs.discard(config_key)
            logger.debug(
                f"[TrainingCoordinator] Cleared regression state for {config_key} "
                "after successful promotion"
            )

    def _on_adaptive_params_changed(self, event: Any) -> None:
        """Handle ADAPTIVE_PARAMS_CHANGED event - react to hyperparameter updates.

        Dec 2025: Wires feedback loop from gauntlet evaluation to training.
        When adaptive parameters are adjusted based on evaluation results:
        1. Log the change for monitoring
        2. Update internal priority state
        3. Could trigger mid-training LR adjustments (future enhancement)

        This closes the feedback loop: gauntlet -> feedback_controller -> training.
        """
        payload = _extract_event_payload(event)

        config_key = extract_config_key(payload)
        actions = payload.get("actions_taken", [])
        reason = payload.get("reason", "unknown")

        self._events_processed += 1

        logger.info(
            f"[TrainingCoordinator] Adaptive params changed: config={config_key or 'unknown'}, "
            f"actions={actions}, reason={reason}"
        )

        # Track configs with recent adaptive adjustments for priority decisions
        if config_key:
            if not hasattr(self, '_adaptive_adjusted_configs'):
                self._adaptive_adjusted_configs = {}
            self._adaptive_adjusted_configs[config_key] = {
                "timestamp": time.time(),
                "actions": actions,
                "reason": reason,
            }

    @property
    def cluster_healthy(self) -> bool:
        """Check if cluster is healthy for training."""
        return self._cluster_healthy

    @property
    def cluster_capacity(self) -> float:
        """Get current cluster capacity (0.0-1.0)."""
        return self._cluster_capacity

    # =========================================================================
    # CoordinatorProtocol Implementation (December 2025 - Phase 14)
    # =========================================================================

    @property
    def name(self) -> str:
        """Coordinator name for identification."""
        return "TrainingCoordinator"

    @property
    def status(self) -> CoordinatorStatus:
        """Current status of the coordinator."""
        return self._status

    @property
    def uptime_seconds(self) -> float:
        """Time since coordinator started, in seconds."""
        if self._start_time <= 0:
            return 0.0
        return max(0.0, time.time() - self._start_time)

    async def start(self) -> None:
        """Start the coordinator (already running from __init__)."""
        if self._status == CoordinatorStatus.RUNNING:
            return
        self._status = CoordinatorStatus.RUNNING
        self._start_time = time.time()
        register_coordinator(self)
        logger.info(f"[{self.name}] Started")

    async def stop(self) -> None:
        """Stop the coordinator."""
        self._status = CoordinatorStatus.STOPPING
        unregister_coordinator(self.name)
        self._status = CoordinatorStatus.STOPPED
        logger.info(f"[{self.name}] Stopped")


# Global singleton
_coordinator: TrainingCoordinator | None = None
_coordinator_lock = threading.Lock()


def get_training_coordinator(use_nfs: bool = True) -> TrainingCoordinator:
    """Get the global training coordinator singleton."""
    global _coordinator
    with _coordinator_lock:
        if _coordinator is None:
            _coordinator = TrainingCoordinator(use_nfs=use_nfs)
            # Register with orchestrator registry for visibility (December 2025)
            if HAS_COORDINATOR_REGISTRY and registry_register is not None:
                try:
                    registry_register(
                        name="training_coordinator",
                        coordinator=_coordinator,
                        health_callback=lambda: True,  # Always healthy if exists
                        shutdown_callback=_coordinator.close,
                        metadata={"use_nfs": use_nfs},
                    )
                    logger.debug("Registered training_coordinator with orchestrator registry")
                except (AttributeError, RuntimeError, TypeError, ValueError) as e:
                    logger.debug(f"Could not register with orchestrator registry: {e}")
        return _coordinator


def reset_training_coordinator() -> None:
    """Reset the global TrainingCoordinator singleton (closes DB connection cleanly)."""
    global _coordinator
    with _coordinator_lock:
        if _coordinator is not None:
            _coordinator.close()
            _coordinator = None


# Convenience functions

def request_training_slot(
    board_type: str,
    num_players: int,
    model_version: str = "",
    metadata: dict[str, Any] | None = None,
) -> str | None:
    """Request a training slot for a config.

    Returns:
        job_id if slot acquired, None otherwise
    """
    return get_training_coordinator().start_training(
        board_type, num_players, model_version, metadata
    )


def release_training_slot(
    job_id: str,
    status: str = "completed",
    final_val_loss: float | None = None,
    final_elo: float | None = None,
) -> bool:
    """Release a training slot."""
    return get_training_coordinator().complete_training(
        job_id, status, final_val_loss, final_elo
    )


def update_training_progress(
    job_id: str,
    epochs_completed: int = 0,
    best_val_loss: float = float("inf"),
    current_elo: float = 0.0,
) -> bool:
    """Update training progress."""
    return get_training_coordinator().update_progress(
        job_id, epochs_completed, best_val_loss, current_elo
    )


def can_train(board_type: str, num_players: int) -> bool:
    """Check if training can start for a config."""
    return get_training_coordinator().can_start_training(board_type, num_players)


def get_training_status() -> dict[str, Any]:
    """Get cluster-wide training status."""
    return get_training_coordinator().get_status()


@contextmanager
def training_slot(
    board_type: str,
    num_players: int,
    model_version: str = "",
    timeout: int = 60,
) -> Generator[str | None]:
    """Context manager for training slot.

    Usage:
        with training_slot("square8", 2) as job_id:
            if job_id:
                # Run training
                for epoch in range(100):
                    update_training_progress(job_id, epoch, val_loss)
            else:
                print("Training slot not available")
    """
    coordinator = get_training_coordinator()

    # Wait for slot if needed (always try at least once even when timeout <= 0)
    start_time = time.time()
    job_id = None

    if timeout <= 0:
        job_id = coordinator.start_training(board_type, num_players, model_version)
    else:
        while time.time() - start_time < timeout:
            job_id = coordinator.start_training(board_type, num_players, model_version)
            if job_id:
                break
            time.sleep(5)

    try:
        yield job_id
    except BaseException:
        if job_id:
            coordinator.complete_training(job_id, status="failed")
        raise
    else:
        if job_id:
            coordinator.complete_training(job_id, status="completed")


def wire_training_events() -> TrainingCoordinator:
    """Wire training coordinator to the event bus for automatic updates.

    Subscribes to:
    - TRAINING_STARTED: Track new training jobs
    - TRAINING_PROGRESS: Update training progress
    - TRAINING_COMPLETED: Mark training complete
    - TRAINING_FAILED: Handle training failures

    Returns:
        The configured TrainingCoordinator instance
    """
    coordinator = get_training_coordinator()

    try:
        # Use unified event router (consolidated from data_events)
        from app.coordination.event_router import DataEventType, subscribe

        def _on_training_started(event: Any) -> None:
            """Handle training start event."""
            payload = _extract_event_payload(event)
            job_id = payload.get("job_id")
            board_type = payload.get("board_type")
            num_players = payload.get("num_players")
            if job_id and board_type and num_players:
                # Training already registered - just log
                logger.info(f"[TrainingCoordinator] Training started: {job_id}")

        def _on_training_progress(event: Any) -> None:
            """Handle training progress update."""
            payload = _extract_event_payload(event)
            job_id = payload.get("job_id")
            if not job_id:
                return
            raw_epoch = _first_not_none(payload.get("epochs_completed"), payload.get("epoch"), 0)
            try:
                epochs_completed = max(0, int(raw_epoch))
            except (TypeError, ValueError):
                epochs_completed = 0
            raw_loss = _first_not_none(payload.get("loss"), payload.get("val_loss"))
            best_val_loss = _coerce_finite_float(raw_loss, default=float("inf"))
            if best_val_loss is None:
                best_val_loss = float("inf")
            current_elo = _coerce_finite_float(
                _first_not_none(payload.get("current_elo"), payload.get("elo")),
                default=0.0,
            ) or 0.0
            coordinator.update_progress(
                job_id,
                epochs_completed=epochs_completed,
                best_val_loss=best_val_loss,
                current_elo=current_elo,
            )

        def _on_training_completed(event: Any) -> None:
            """Handle training completion."""
            payload = _extract_event_payload(event)
            job_id = payload.get("job_id")
            raw_loss = _first_not_none(
                payload.get("final_val_loss"),
                payload.get("final_loss"),
                payload.get("val_loss"),
            )
            final_loss = _coerce_finite_float(raw_loss, default=None)
            elo = _coerce_finite_float(
                _first_not_none(payload.get("final_elo"), payload.get("elo")),
                default=None,
            )
            if job_id:
                coordinator.complete_training(
                    job_id,
                    status="completed",
                    final_val_loss=final_loss,
                    final_elo=elo,
                )

        def _on_training_failed(event: Any) -> None:
            """Handle training failure."""
            payload = _extract_event_payload(event)
            job_id = payload.get("job_id")
            error = payload.get("error", "Unknown error")
            if job_id:
                logger.warning(f"[TrainingCoordinator] Training failed for {job_id}: {error}")
                coordinator.complete_training(job_id, status="failed")

        subscribe(DataEventType.TRAINING_STARTED, _on_training_started)
        subscribe(DataEventType.TRAINING_PROGRESS, _on_training_progress)
        subscribe(DataEventType.TRAINING_COMPLETED, _on_training_completed)
        subscribe(DataEventType.TRAINING_FAILED, _on_training_failed)

        logger.info("[TrainingCoordinator] Wired to event router (TRAINING_STARTED, TRAINING_PROGRESS, TRAINING_COMPLETED, TRAINING_FAILED)")

    except ImportError:
        logger.warning("[TrainingCoordinator] data_events not available, running without event bus")

    return coordinator


# ============================================
# TrainingCoordinatorDaemon - HandlerBase wrapper
# January 3, 2026: Sprint 13.1 consolidation
# ============================================

# Import HandlerBase for daemon wrapper
try:
    from app.coordination.handler_base import HandlerBase
    HAS_HANDLER_BASE = True
except ImportError:
    HAS_HANDLER_BASE = False
    HandlerBase = object  # type: ignore[misc, assignment]


class TrainingCoordinatorDaemon(HandlerBase if HAS_HANDLER_BASE else object):
    """HandlerBase wrapper for TrainingCoordinator.

    January 3, 2026: Sprint 13.1 - Migrates TrainingCoordinator to HandlerBase
    pattern for standardized lifecycle management, health checks, and event handling.

    This daemon provides:
    - Periodic stale job cleanup (every cycle_interval seconds)
    - Standardized health_check() for DaemonManager integration
    - Event-driven architecture via HandlerBase subscriptions
    - Unified lifecycle (start/stop) with graceful shutdown

    Usage:
        from app.coordination.training_coordinator import (
            get_training_coordinator_daemon,
        )

        daemon = get_training_coordinator_daemon()
        await daemon.start()

        # Daemon runs periodic cleanup in background
        # Stop gracefully when done
        await daemon.stop()
    """

    _event_source = "TrainingCoordinatorDaemon"

    def __init__(self, use_nfs: bool = True, cycle_interval: float = 300.0):
        """Initialize the training coordinator daemon.

        Args:
            use_nfs: Whether to use NFS for cluster-wide coordination
            cycle_interval: Seconds between cleanup cycles (default 5 minutes)
        """
        if not HAS_HANDLER_BASE:
            raise ImportError("HandlerBase not available for TrainingCoordinatorDaemon")

        super().__init__(
            name="training_coordinator_daemon",
            cycle_interval=cycle_interval,
            dedup_enabled=True,
        )

        # Get or create the underlying TrainingCoordinator
        self._coordinator = get_training_coordinator(use_nfs=use_nfs)
        self._use_nfs = use_nfs

        # Quality gate state (Sprint 13.1)
        self._quality_blocked_configs: set[str] = set()

        logger.info(
            f"[TrainingCoordinatorDaemon] Initialized with cycle_interval={cycle_interval}s"
        )

    @property
    def coordinator(self) -> TrainingCoordinator:
        """Get the underlying TrainingCoordinator instance."""
        return self._coordinator

    async def _on_start(self) -> None:
        """Called before main loop starts.

        Initializes NFS/SQLite if needed and subscribes to cluster events.
        """
        # Coordinator already initializes in __init__, just log
        logger.info(
            f"[TrainingCoordinatorDaemon] Starting (db_path={self._coordinator._db_path})"
        )

    async def _on_stop(self) -> None:
        """Called after main loop stops.

        Performs graceful shutdown of the coordinator.
        """
        logger.info("[TrainingCoordinatorDaemon] Stopping...")
        self._coordinator.close()

    async def _run_cycle(self) -> None:
        """Main work loop - runs periodic cleanup.

        Called every cycle_interval seconds by HandlerBase.
        """
        try:
            # Cleanup stale training jobs
            cleaned = self._coordinator._cleanup_stale_jobs()
            if cleaned > 0:
                logger.info(f"[TrainingCoordinatorDaemon] Cleaned up {cleaned} stale jobs")

            # Update stats
            self._stats.cycles_completed += 1
            self._stats.last_activity = time.time()

        except (OSError, RuntimeError, sqlite3.Error, ValueError, TypeError) as e:
            logger.error(f"[TrainingCoordinatorDaemon] Cycle error: {e}")
            self._stats.errors_count += 1
            self._stats.last_error = str(e)

    def _get_event_subscriptions(self) -> dict[str, Any]:
        """Get event subscriptions for this daemon.

        Returns:
            Dict mapping event names to handlers
        """
        return {
            # Cluster health events (forwarded to coordinator)
            "P2P_CLUSTER_HEALTHY": self._on_cluster_healthy,
            "P2P_CLUSTER_UNHEALTHY": self._on_cluster_unhealthy,
            "CLUSTER_CAPACITY_CHANGED": self._on_capacity_changed,
            # Quality gate events (Sprint 13.1)
            "TRAINING_BLOCKED_BY_QUALITY": self._on_training_blocked,
            "QUALITY_SCORE_UPDATED": self._on_quality_updated,
        }

    async def _on_cluster_healthy(self, event: Any) -> None:
        """Handle cluster healthy event."""
        self._coordinator._on_cluster_healthy(event)

    async def _on_cluster_unhealthy(self, event: Any) -> None:
        """Handle cluster unhealthy event."""
        self._coordinator._on_cluster_unhealthy(event)

    async def _on_capacity_changed(self, event: Any) -> None:
        """Handle capacity changed event."""
        self._coordinator._on_capacity_changed(event)

    async def _on_training_blocked(self, event: Any) -> None:
        """Handle TRAINING_BLOCKED_BY_QUALITY event.

        Sprint 13.1: Quality gate - block training for configs with low quality.
        """
        payload = self._get_payload(event)
        config_key = self._extract_config_key(payload)
        reason = payload.get("reason", "low_quality")

        if config_key != "unknown":
            self._quality_blocked_configs.add(config_key)
            logger.warning(
                f"[TrainingCoordinatorDaemon] Quality gate blocked: {config_key} ({reason})"
            )

    async def _on_quality_updated(self, event: Any) -> None:
        """Handle QUALITY_SCORE_UPDATED event.

        Sprint 13.1: Unblock configs that meet quality threshold.
        """
        payload = self._get_payload(event)
        config_key = self._extract_config_key(payload)
        quality_score = _coerce_finite_float(payload.get("quality_score"), default=None)

        # Unblock if quality is above threshold (0.65 default)
        quality_threshold = 0.65
        if (
            quality_score is not None
            and quality_score >= quality_threshold
            and config_key in self._quality_blocked_configs
        ):
            self._quality_blocked_configs.discard(config_key)
            logger.info(
                f"[TrainingCoordinatorDaemon] Quality gate cleared: "
                f"{config_key} (score={quality_score:.2f})"
            )

    def is_quality_blocked(self, config_key: str) -> bool:
        """Check if a config is blocked by quality gate.

        Sprint 13.1: Quality gate integration.

        Args:
            config_key: Configuration key (e.g., "hex8_2p")

        Returns:
            True if blocked by quality gate
        """
        return config_key in self._quality_blocked_configs

    def health_check(self) -> HealthCheckResult:
        """Return health check for DaemonManager integration.

        Returns:
            HealthCheckResult with combined daemon and coordinator health.
        """
        # Get coordinator health
        coord_health = self._coordinator.health_check()

        # Combine with daemon-specific metrics
        details = {
            **coord_health.details,
            "daemon_running": self._running,
            "cycles_completed": self._stats.cycles_completed,
            "quality_blocked_configs": list(self._quality_blocked_configs),
            "last_cycle_time": self._stats.last_activity,
        }

        # Daemon is healthy if coordinator is healthy and daemon is actually running
        daemon_running = bool(self._running)
        healthy = coord_health.healthy and daemon_running

        return HealthCheckResult(
            healthy=healthy,
            status=CoordinatorStatus.RUNNING if healthy else CoordinatorStatus.DEGRADED,
            message=f"TrainingCoordinatorDaemon: {coord_health.message}",
            details=details,
        )


# Daemon singleton
_daemon: TrainingCoordinatorDaemon | None = None
_daemon_lock = threading.Lock()


def get_training_coordinator_daemon(
    use_nfs: bool = True,
    cycle_interval: float = 300.0,
) -> TrainingCoordinatorDaemon:
    """Get the singleton TrainingCoordinatorDaemon instance.

    Args:
        use_nfs: Whether to use NFS for cluster coordination
        cycle_interval: Seconds between cleanup cycles

    Returns:
        TrainingCoordinatorDaemon singleton
    """
    global _daemon
    with _daemon_lock:
        if _daemon is None:
            _daemon = TrainingCoordinatorDaemon(
                use_nfs=use_nfs,
                cycle_interval=cycle_interval,
            )
        return _daemon


def reset_training_coordinator_daemon() -> None:
    """Reset the daemon singleton (for testing)."""
    global _daemon
    with _daemon_lock:
        if _daemon is not None:
            if _daemon._running:
                logger.warning("[TrainingCoordinatorDaemon] Resetting running daemon")
            _daemon = None


__all__ = [
    "HAS_DATA_CATALOG",
    "HAS_SYNC_FACADE",
    "HEARTBEAT_INTERVAL_SECONDS",
    "MAX_CONCURRENT_TRAINING_SAME_CONFIG",
    "MAX_TOTAL_CONCURRENT_TRAINING",
    "STALE_CHECK_INTERVAL_SECONDS",
    "TRAINING_TIMEOUT_HOURS",
    "DistributedLock",
    "TrainingCoordinator",
    "TrainingCoordinatorDaemon",
    "TrainingJob",
    "can_train",
    "get_data_registry",
    "get_sync_facade",
    "get_training_coordinator",
    "get_training_coordinator_daemon",
    "get_training_status",
    "release_training_slot",
    "request_training_slot",
    "reset_training_coordinator",
    "reset_training_coordinator_daemon",
    "training_slot",
    "update_training_progress",
    "wire_training_events",
]


# CLI interface
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Training coordination management")
    parser.add_argument("--status", action="store_true", help="Show training status")
    parser.add_argument("--history", action="store_true", help="Show training history")
    parser.add_argument("--cleanup", action="store_true", help="Cleanup stale jobs")
    parser.add_argument("--board", type=str, help="Board type filter")
    parser.add_argument("--players", type=int, help="Number of players filter")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    coordinator = get_training_coordinator()

    if args.status:
        status = coordinator.get_status()
        print(json.dumps(status, indent=2))

    elif args.history:
        history = coordinator.get_training_history(
            board_type=args.board,
            num_players=args.players,
            limit=20
        )
        for entry in history:
            print(
                f"{entry['job_id']}: {entry['status']} "
                f"(loss={entry.get('final_val_loss', 'N/A')}, "
                f"elo={entry.get('final_elo', 'N/A')})"
            )

    elif args.cleanup:
        cleaned = coordinator._cleanup_stale_jobs()
        print(f"Cleaned up {cleaned} stale jobs")

    else:
        parser.print_help()
