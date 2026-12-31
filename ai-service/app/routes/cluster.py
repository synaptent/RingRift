"""Cluster Monitoring Routes for RingRift AI Service.

Provides admin/debug endpoints for cluster health and sync status:
- GET /cluster/status - Cluster health summary
- GET /cluster/sync/status - Sync daemon status
- GET /cluster/manifest - Manifest inspection
- POST /cluster/sync/trigger - Manual sync trigger (admin)
- GET /cluster/nodes - Node inventory list
- GET /cluster/nodes/{node_id} - Specific node details

The GET routes only report what already runs in this service. They never create a part
that is missing: its values are null, or the answer is 503 "... not running".

Usage:
    from app.routes import include_all_routes

    include_all_routes(app, verify_admin=verify_admin_api_key)
"""

from __future__ import annotations

import asyncio
import logging
import socket
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.routes.running_parts import (
    running_backpressure_monitor,
    running_cluster_manifest,
    running_component_registry,
    running_daemon_manager,
    running_event_router,
    running_sync_daemon,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/cluster", tags=["cluster"])
# Actions, not reports. include_all_routes mounts these behind the admin check.
admin_router = APIRouter(prefix="/cluster", tags=["cluster"])

__all__ = ["admin_router", "router"]


# =============================================================================
# Response Models
# =============================================================================


class ClusterStatusResponse(BaseModel):
    """Cluster health summary response."""
    node_id: str = Field(..., description="Local node identifier")
    is_leader: bool = Field(..., description="Whether this node is the cluster leader")
    leader_id: str | None = Field(None, description="Current leader node ID")
    p2p_running: bool = Field(True, description="False when the P2P daemon does not answer; the numbers are then null")
    alive_peers: int | None = Field(..., description="Number of alive peers")
    total_peers: int | None = Field(..., description="Total number of configured peers")
    uptime_seconds: float | None = Field(..., description="P2P daemon uptime, null when P2P does not send it")
    job_count: int | None = Field(None, description="Active jobs on cluster, null when P2P does not send it")
    cluster_healthy: bool = Field(..., description="Overall cluster health status")


class SyncStatusResponse(BaseModel):
    """Sync daemon status response."""
    node_id: str = Field(..., description="Local node identifier")
    running: bool = Field(..., description="Whether sync daemon is running")
    last_sync_time: float | None = Field(None, description="Unix timestamp of last sync, null when unknown or never")
    pending_syncs: int | None = Field(None, description="Number of pending sync operations, null when unknown")
    games_synced: int | None = Field(None, description="Total games synced, null when unknown")
    models_synced: int | None = Field(None, description="Total models synced, null when unknown")
    bytes_transferred: int | None = Field(None, description="Total bytes transferred, null when unknown")
    errors: list[str] = Field(default_factory=list, description="Says when a sync has failed since the daemon started")


class ManifestSummaryResponse(BaseModel):
    """Manifest summary response."""
    node_id: str = Field(..., description="Local node identifier")
    total_games: int = Field(..., description="Total unique games in manifest")
    total_models: int = Field(..., description="Total models tracked")
    total_npz_files: int = Field(..., description="Total NPZ training files")
    games_by_config: dict[str, int] = Field(default_factory=dict, description="Game counts by config")
    under_replicated_count: int = Field(0, description="Games with < 2 replicas")
    nodes_with_data: int = Field(0, description="Nodes with registered data")


class NodeInventoryResponse(BaseModel):
    """Node inventory response."""
    node_id: str = Field(..., description="Node identifier")
    game_count: int = Field(0, description="Games on this node")
    model_count: int = Field(0, description="Models on this node")
    npz_count: int = Field(0, description="NPZ files on this node")
    disk_usage_percent: float | None = Field(None, description="Disk usage percentage")
    disk_free_gb: float | None = Field(None, description="Free disk space in GB")
    is_training: bool = Field(False, description="Whether node is training")
    is_selfplaying: bool = Field(False, description="Whether node is running selfplay")
    last_seen: float | None = Field(None, description="Unix timestamp of last contact, null when unknown")


class SyncTriggerRequest(BaseModel):
    """Request body for manual sync trigger."""
    board_type: str | None = Field(None, description="Optional board type filter")
    num_players: int | None = Field(None, description="Optional player count filter")
    priority: bool = Field(False, description="Use priority sync mode")


class SyncTriggerResponse(BaseModel):
    """Response for sync trigger."""
    triggered: bool = Field(..., description="Whether sync was triggered")
    message: str = Field(..., description="Status message")


# =============================================================================
# Helper Functions
# =============================================================================


def _get_p2p_status() -> dict[str, Any] | None:
    """Get P2P daemon status via HTTP."""
    try:
        import urllib.request
        import json
        from app.config.ports import get_p2p_status_url

        url = get_p2p_status_url()
        with urllib.request.urlopen(url, timeout=2) as response:
            status = json.loads(response.read().decode())
            return status if isinstance(status, dict) else None
    except (OSError, ValueError, json.JSONDecodeError, TimeoutError):
        return None


def _read_peers(p2p_status: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every peer in a P2P status answer, alive or not.

    P2P sends dicts with the node id as key. "all_peers" has every known peer; "peers"
    leaves out those that are not alive.
    """
    peers = p2p_status.get("all_peers", p2p_status.get("peers"))
    return [peer for peer in peers.values() if isinstance(peer, dict)] if isinstance(peers, dict) else []


def _require_cluster_manifest():
    """Return the manifest this service already uses, or answer 503."""
    manifest = running_cluster_manifest()
    if manifest is None:
        raise HTTPException(status_code=503, detail="Manifest not running")
    return manifest


def _read_sync_status() -> dict[str, Any]:
    """Status of the sync daemon that runs here, without creating one.

    The daemon manager runs a sync daemon of its own. Of that one only the state is
    known, so the numbers are left out.
    """
    daemon = running_sync_daemon()
    status = daemon.get_status() if daemon is not None else {}
    if status.get("running"):
        return status

    manager = running_daemon_manager()
    if manager is not None:
        from app.coordination.daemon_types import DaemonState

        managed = manager.get_status().get("daemons", {}).get("auto_sync", {})
        if managed.get("state") == DaemonState.RUNNING.value:
            return {"running": True}

    return {"running": False}


def _get_sync_daemon():
    """Get the AutoSyncDaemon, and create it if needed. Not for routes that only read."""
    try:
        from app.coordination.auto_sync_daemon import get_auto_sync_daemon
        return get_auto_sync_daemon()
    except ImportError:
        return None


# =============================================================================
# Endpoints
# =============================================================================


@router.get("/status", response_model=ClusterStatusResponse)
async def get_cluster_status():
    """Get cluster health summary.

    Returns overall cluster health including:
    - Leader election status
    - Peer connectivity
    - Active job counts
    """
    p2p_status = await asyncio.to_thread(_get_p2p_status)

    if p2p_status is None:
        # P2P daemon not running - return degraded status
        return ClusterStatusResponse(
            node_id=socket.gethostname(),
            is_leader=False,
            leader_id=None,
            p2p_running=False,
            alive_peers=None,
            total_peers=None,
            uptime_seconds=None,
            job_count=None,
            cluster_healthy=False,
        )

    peers = _read_peers(p2p_status)
    alive_peers = sum(1 for p in peers if p.get("is_alive"))

    return ClusterStatusResponse(
        node_id=p2p_status.get("node_id", socket.gethostname()),
        is_leader=p2p_status.get("is_leader", False),
        leader_id=p2p_status.get("leader_id"),
        alive_peers=alive_peers,
        total_peers=len(peers),
        # P2P does not send these two today
        uptime_seconds=p2p_status.get("uptime"),
        job_count=p2p_status.get("job_count"),
        cluster_healthy=alive_peers > 0 and p2p_status.get("leader_id") is not None,
    )


@router.get("/sync/status", response_model=SyncStatusResponse)
async def get_sync_status():
    """Get sync daemon status.

    Returns sync daemon metrics including:
    - Running state
    - Pending operations
    - Transfer statistics
    """
    status = _read_sync_status()
    stats = status.get("stats")
    if stats is None:
        return SyncStatusResponse(node_id=socket.gethostname(), running=status["running"])

    return SyncStatusResponse(
        node_id=status.get("node_id", socket.gethostname()),
        running=status.get("running", False),
        last_sync_time=stats.get("last_sync_time") or None,
        games_synced=stats.get("games_synced"),
        # The daemon does not send these three today
        pending_syncs=status.get("pending_games"),
        models_synced=stats.get("models_synced"),
        bytes_transferred=stats.get("bytes_transferred"),
        errors=["A sync has failed. The details are in the log"] if stats.get("failed_syncs") else [],
    )


@router.get("/manifest", response_model=ManifestSummaryResponse)
async def get_manifest_summary():
    """Get cluster manifest summary.

    Returns manifest statistics including:
    - Data counts by type
    - Games by configuration
    - Replication health
    """
    manifest = _require_cluster_manifest()
    stats = await asyncio.to_thread(manifest.get_cluster_stats)

    return ManifestSummaryResponse(
        node_id=manifest.node_id,
        total_games=stats.get("total_games", 0),
        total_models=stats.get("total_models", 0),
        total_npz_files=stats.get("total_npz_files", 0),
        games_by_config=stats.get("games_by_config", {}),
        under_replicated_count=stats.get("under_replicated_count", 0),
        nodes_with_data=stats.get("nodes_with_data", 0),
    )


def _describe_node(manifest: Any, node_id: str, peers: dict[str, dict[str, Any]]) -> NodeInventoryResponse:
    """Describe what the manifest and P2P know about a node."""
    inventory = manifest.get_node_inventory(node_id)
    capacity = inventory.capacity
    return NodeInventoryResponse(
        node_id=node_id,
        game_count=inventory.game_count,
        model_count=inventory.model_count,
        npz_count=inventory.npz_count,
        disk_usage_percent=capacity.usage_percent if capacity else None,
        disk_free_gb=capacity.free_bytes / (1024**3) if capacity else None,
        is_training=False,  # Would need job tracking
        is_selfplaying=False,  # Would need job tracking
        last_seen=peers.get(node_id, {}).get("last_heartbeat") or None,
    )


def _describe_all_nodes(
    manifest: Any, peers: dict[str, dict[str, Any]]
) -> list[NodeInventoryResponse]:
    """Read node list and per-node inventory off the event loop."""
    return [_describe_node(manifest, node_id, peers) for node_id in manifest.get_all_nodes()]


def _describe_node_if_known(
    manifest: Any,
    node_id: str,
    peers: dict[str, dict[str, Any]],
    p2p_status: dict[str, Any],
) -> NodeInventoryResponse | None:
    """Read one node's inventory off the event loop, returning None if unknown."""
    node = _describe_node(manifest, node_id, peers)
    known = node_id in peers or node_id in (manifest.node_id, p2p_status.get("node_id"))
    # The manifest's own node list leaves out nodes whose disk was last measured over an hour ago
    has_data = node.game_count or node.model_count or node.npz_count or node.disk_free_gb is not None
    if not known and not has_data and node_id not in manifest.get_all_nodes():
        return None
    return node


@router.get("/nodes", response_model=list[NodeInventoryResponse])
async def list_nodes():
    """List all nodes with their inventory.

    Returns inventory for all known nodes including:
    - Data counts
    - Disk usage
    - Activity status
    """
    manifest = _require_cluster_manifest()
    peers = {
        peer.get("node_id"): peer
        for peer in _read_peers((await asyncio.to_thread(_get_p2p_status)) or {})
    }

    return await asyncio.to_thread(_describe_all_nodes, manifest, peers)


@router.get("/nodes/{node_id}", response_model=NodeInventoryResponse)
async def get_node_details(node_id: str):
    """Get detailed inventory for a specific node.

    Args:
        node_id: Node identifier

    Returns:
        Detailed node inventory
    """
    manifest = _require_cluster_manifest()

    p2p_status = (await asyncio.to_thread(_get_p2p_status)) or {}
    peers = {peer.get("node_id"): peer for peer in _read_peers(p2p_status)}
    node = await asyncio.to_thread(_describe_node_if_known, manifest, node_id, peers, p2p_status)
    if node is None:
        raise HTTPException(status_code=404, detail=f"Node not found: {node_id}")
    return node


@admin_router.post("/sync/trigger", response_model=SyncTriggerResponse)
async def trigger_sync(request: SyncTriggerRequest | None = None):
    """Manually trigger a sync operation.

    Optionally filter by board type and player count.

    Args:
        request: Optional sync parameters
    """
    daemon = _get_sync_daemon()

    if daemon is None:
        return SyncTriggerResponse(
            triggered=False,
            message="Sync daemon not available",
        )

    try:
        # Start daemon if not running
        if not daemon._running:
            await daemon.start()

        # Trigger sync
        await daemon.trigger_sync()

        msg = "Sync triggered successfully"
        if request and request.board_type:
            msg += f" for {request.board_type}"
            if request.num_players:
                msg += f"_{request.num_players}p"

        return SyncTriggerResponse(
            triggered=True,
            message=msg,
        )

    except Exception as e:
        logger.error(f"Sync trigger failed: {e}")
        return SyncTriggerResponse(
            triggered=False,
            message=f"Sync trigger failed: {str(e)}",
        )


@router.get("/health")
async def cluster_health_check():
    """Quick cluster health check.

    Returns 200 if cluster is healthy, 503 otherwise.
    Suitable for load balancer health checks.
    """
    p2p_status = await asyncio.to_thread(_get_p2p_status)

    if p2p_status is None:
        raise HTTPException(status_code=503, detail="P2P daemon not running")

    alive_peers = sum(1 for p in _read_peers(p2p_status) if p.get("is_alive"))

    if alive_peers == 0:
        raise HTTPException(status_code=503, detail="No alive peers")

    if p2p_status.get("leader_id") is None:
        raise HTTPException(status_code=503, detail="No leader elected")

    return {
        "status": "healthy",
        "leader": p2p_status.get("leader_id"),
        "alive_peers": alive_peers,
    }


@router.get("/config")
async def get_cluster_config():
    """Get cluster configuration summary.

    Returns configured hosts and sync settings.
    """
    try:
        from app.config.cluster_config import load_cluster_config

        # This debug endpoint should reflect the current on-disk config instead
        # of any cached bootstrap snapshot.
        cluster_cfg = await asyncio.to_thread(load_cluster_config, force_reload=True)

        if not cluster_cfg.hosts_raw:
            return {"configured": False, "hosts": [], "sync_routing": {}}

        hosts = list(cluster_cfg.hosts_raw.keys())
        sync_routing = cluster_cfg.sync_routing

        return {
            "configured": True,
            "host_count": len(hosts),
            "hosts": hosts,
            "priority_hosts": sync_routing.priority_hosts,
            "max_disk_usage_percent": sync_routing.max_disk_usage_percent,
        }

    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return {"configured": False, "error": "Failed to load cluster configuration"}


# =============================================================================
# Aggregated Health Endpoint (December 2025)
# =============================================================================


class AggregatedHealthResponse(BaseModel):
    """Aggregated health response from all cluster subsystems."""
    overall_healthy: bool = Field(..., description="True if all critical systems healthy")
    overall_status: str = Field(..., description="Status: healthy, degraded, unhealthy, or not_running")
    timestamp: float = Field(..., description="Unix timestamp of health check")

    not_running: list[str] = Field(
        default_factory=list,
        description="Parts that do not run in this service. Their values below are null: neither healthy nor zero",
    )

    # P2P mesh status
    p2p_healthy: bool | None = Field(None, description="P2P mesh connectivity")
    p2p_leader: str | None = Field(None, description="Current P2P leader")
    p2p_alive_peers: int | None = Field(None, description="Number of alive P2P peers")
    p2p_total_peers: int | None = Field(None, description="Total configured P2P peers")

    # Daemon health
    daemon_healthy: bool | None = Field(None, description="No daemon has failed")
    daemon_running_count: int | None = Field(None, description="Number of running daemons")
    daemon_total_count: int | None = Field(None, description="Total registered daemons")
    daemon_unhealthy: list[str] = Field(default_factory=list, description="Names of the failed daemons")

    # Component registry health
    components_healthy: bool | None = Field(None, description="All components healthy")
    components_registered: int | None = Field(None, description="Total registered components")
    components_instantiated: int | None = Field(None, description="Instantiated components")
    components_unhealthy: list[str] = Field(default_factory=list, description="Unhealthy component names")

    # Backpressure status, as last measured
    backpressure_measured_at: float | None = Field(None, description="Unix timestamp of the measurement")
    backpressure_ok: bool | None = Field(None, description="Backpressure within acceptable range")
    backpressure_overall: float | None = Field(None, description="Overall backpressure (0-1)")
    spawn_rate_multiplier: float | None = Field(None, description="Spawn rate multiplier (0-1)")
    should_pause: bool | None = Field(None, description="Whether spawning should pause")

    # Event system health
    events_healthy: bool | None = Field(None, description="Event router operational, null when the router does not send it")
    events_queue_depth: int | None = Field(None, description="Pending event queue depth, null when the router does not send it")
    events_total_processed: int | None = Field(None, description="Total events processed, null when the router does not send it")

    # Sync status
    sync_running: bool | None = Field(None, description="Sync daemon running")
    sync_pending: int | None = Field(None, description="Pending sync operations")

    # Errors
    errors: list[str] = Field(default_factory=list, description="Error messages during health check")


@router.get("/health/aggregated", response_model=AggregatedHealthResponse)
async def get_aggregated_health():
    """Get comprehensive aggregated health from all cluster subsystems.

    Aggregates health data from:
    - P2P mesh network (connectivity, leader election)
    - DaemonManager (daemon lifecycle health)
    - ComponentRegistry (component instantiation health)
    - BackpressureMonitor (system load)
    - EventRouter (event processing)
    - SyncDaemon (data synchronization)

    Returns overall_healthy=True only if all critical systems are operational. Parts that
    do not run in this service are listed in not_running, and it does not start them.
    """
    errors: list[str] = []
    response = AggregatedHealthResponse(
        overall_healthy=True,
        overall_status="healthy",
        timestamp=time.time(),
    )

    not_running = response.not_running

    # 1. P2P mesh health
    p2p_status = await asyncio.to_thread(_get_p2p_status)
    if p2p_status is not None:
        response.p2p_healthy = True
        response.p2p_leader = p2p_status.get("leader_id")
        peers = _read_peers(p2p_status)
        response.p2p_alive_peers = sum(1 for p in peers if p.get("is_alive"))
        response.p2p_total_peers = len(peers)

        # P2P unhealthy if no leader or no alive peers
        if response.p2p_leader is None:
            response.p2p_healthy = False
            errors.append("P2P: No leader elected")
        if response.p2p_alive_peers == 0:
            response.p2p_healthy = False
            errors.append("P2P: No alive peers")
    else:
        not_running.append("p2p")
        errors.append("P2P: Daemon not running")

    # 2. Daemon health from DaemonManager
    manager = running_daemon_manager()
    if manager is None:
        not_running.append("daemons")
    else:
        from app.coordination.daemon_types import DaemonState

        # The last two are failures as well: the import failed, or it failed too often
        failed_states = {DaemonState.FAILED.value, DaemonState.IMPORT_FAILED.value, DaemonState.DEGRADED.value}
        try:
            daemons = manager.get_status().get("daemons", {})
            running = [name for name, d in daemons.items() if d.get("state") == DaemonState.RUNNING.value]
            failed = [name for name, d in daemons.items() if d.get("state") in failed_states]

            response.daemon_total_count = len(daemons)
            response.daemon_running_count = len(running)
            response.daemon_unhealthy = failed
            response.daemon_healthy = not failed

            if failed:
                errors.append(f"Daemons: {len(failed)} failed")
        except (AttributeError, RuntimeError) as e:
            logger.debug(f"DaemonManager status unavailable: {e}")
            errors.append("Daemons: Status unavailable")

    # 3. Component registry health
    registry = running_component_registry()
    if registry is None:
        not_running.append("components")
    else:
        try:
            health_status = registry.get_health_status()
            unhealthy_count = health_status.get("unhealthy", 0)

            response.components_registered = health_status.get("total_registered", 0)
            response.components_instantiated = health_status.get("instantiated", 0)
            response.components_healthy = unhealthy_count == 0
            response.components_unhealthy = [
                name for name, info in health_status.get("components", {}).items()
                if not info.get("is_healthy", True)
            ]

            if unhealthy_count > 0:
                errors.append(f"Components: {unhealthy_count} unhealthy")
        except (AttributeError, RuntimeError) as e:
            logger.debug(f"ComponentRegistry status unavailable: {e}")
            errors.append("Components: Status unavailable")

    # 4. Backpressure status: the last measurement. Taking a new one can publish an
    # event and create a queue database, so that is left to the parts that act on it.
    monitor = running_backpressure_monitor()
    if monitor is None:
        not_running.append("backpressure")
    else:
        try:
            signal = monitor.get_cached_signal()
            if signal is not None:
                response.backpressure_measured_at = signal.timestamp
                response.backpressure_overall = signal.overall_pressure
                response.spawn_rate_multiplier = signal.spawn_rate_multiplier
                response.should_pause = signal.should_pause
                response.backpressure_ok = signal.is_healthy

                if signal.should_pause:
                    errors.append("Backpressure: Spawning paused due to load")
                elif not signal.is_healthy:
                    errors.append(f"Backpressure: High pressure ({signal.overall_pressure:.1%})")
        except (AttributeError, RuntimeError) as e:
            logger.debug(f"BackpressureMonitor status unavailable: {e}")
            errors.append("Backpressure: Status unavailable")

    # 5. Event router health
    event_router = running_event_router()
    events_ok = True
    if event_router is None:
        not_running.append("events")
    else:
        try:
            stats = event_router.get_stats()
            # The router sends none of these three today
            response.events_queue_depth = stats.get("queue_depth")
            response.events_total_processed = stats.get("total_processed")
            response.events_healthy = stats.get("healthy")

            if response.events_healthy is False:
                events_ok = False
                errors.append("Events: Router unhealthy")
        except (AttributeError, RuntimeError) as e:
            logger.debug(f"EventRouter status unavailable: {e}")
            events_ok = False
            errors.append("Events: Status unavailable")

    # 6. Sync daemon status
    try:
        sync_status = _read_sync_status()
        response.sync_running = sync_status["running"]
        response.sync_pending = sync_status.get("pending_games")
        if not response.sync_running:
            not_running.append("sync")
    except Exception as e:  # noqa: BLE001 - it can also be a database error
        logger.warning(f"Sync daemon status unavailable: {e}")
        errors.append("Sync: Status unavailable")

    # Calculate overall status. The sync daemon does not count towards it, and neither
    # does an event router that runs but does not say whether it is healthy.
    response.errors = errors
    if response.p2p_healthy is not True or response.daemon_healthy is False or response.components_healthy is False:
        response.overall_healthy = False
        response.overall_status = "unhealthy"
    elif any(part != "sync" for part in not_running):
        response.overall_healthy = False
        response.overall_status = "not_running"
    elif response.daemon_healthy is None or response.components_healthy is None:
        response.overall_healthy = False
        response.overall_status = "unhealthy"
    elif not response.backpressure_ok or not events_ok:
        response.overall_healthy = True  # Degraded but not critical
        response.overall_status = "degraded"

    return response
