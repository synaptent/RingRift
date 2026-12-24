"""Peer Network Orchestrator - Handles peer discovery and network management.

January 2026: Created as part of P2POrchestrator decomposition.

Responsibilities:
- Peer discovery and address resolution
- SWIM gossip integration (member alive/failed callbacks)
- Dynamic voter management
- Network partition detection
- Peer reputation and trust scoring
- Local IP caching
- Multi-transport address collection (SWIM/HTTP/SSH)
- Peer snapshot caching with TTL
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING, Any

import aiohttp

from app.core.async_context import safe_create_task
from scripts.p2p.orchestrators.base_orchestrator import BaseOrchestrator, HealthCheckResult

if TYPE_CHECKING:
    from scripts.p2p_orchestrator import P2POrchestrator

logger = logging.getLogger(__name__)


class PeerNetworkOrchestrator(BaseOrchestrator):
    """Orchestrator for peer network management.

    This orchestrator handles all aspects of peer networking in the P2P cluster:
    - Discovering and tracking peer nodes
    - SWIM gossip protocol integration
    - Voter management for quorum
    - Network partition detection
    - Peer health and reputation tracking

    Usage:
        # In P2POrchestrator.__init__:
        self.network = PeerNetworkOrchestrator(self)

        # Get cached peer snapshot:
        peers = self.network.get_cached_peer_snapshot()

        # Handle SWIM events:
        self.network.on_swim_member_alive(member_id)
    """

    # Cache TTL for peer snapshots
    DEFAULT_PEER_CACHE_TTL = 1.0  # seconds

    def __init__(self, p2p: "P2POrchestrator") -> None:
        """Initialize the peer network orchestrator.

        Args:
            p2p: The parent P2POrchestrator instance.
        """
        super().__init__(p2p)

        # Peer snapshot cache
        self._peer_snapshot_cache: list | None = None
        self._peer_snapshot_cache_time: float = 0.0

        # Local IP cache (populated on first call)
        self._local_ips_cache: set[str] | None = None

    @property
    def name(self) -> str:
        """Return the name of this orchestrator."""
        return "peer_network"

    def health_check(self) -> HealthCheckResult:
        """Check the health of peer network orchestrator.

        Returns:
            HealthCheckResult with peer network status details.
        """
        try:
            issues = []

            # Get peer counts
            peer_snapshot = getattr(self._p2p, "_peer_snapshot", None)
            total_peers = 0
            alive_peers = 0

            if peer_snapshot is not None:
                snapshot = peer_snapshot.get_snapshot()
                total_peers = len(snapshot)
                alive_peers = sum(1 for p in snapshot.values() if p.is_alive())

            # Check for network issues
            if total_peers == 0:
                issues.append("No peers discovered")
            elif alive_peers == 0:
                issues.append("All peers unreachable")
            elif alive_peers < total_peers / 2:
                issues.append(f"Low peer availability: {alive_peers}/{total_peers}")

            # Check for partition
            if hasattr(self._p2p, "_detect_network_partition"):
                if self._p2p._detect_network_partition():
                    issues.append("Network partition detected")

            healthy = len(issues) == 0
            message = "Peer network healthy" if healthy else "; ".join(issues)

            return HealthCheckResult(
                healthy=healthy,
                message=message,
                details={
                    "total_peers": total_peers,
                    "alive_peers": alive_peers,
                    "cache_age": time.time() - self._peer_snapshot_cache_time,
                    "issues": issues,
                },
            )
        except Exception as e:
            return HealthCheckResult(
                healthy=False,
                message=f"Health check failed: {e}",
                details={"error": str(e)},
            )

    # =========================================================================
    # Peer Snapshot Management
    # =========================================================================

    def get_cached_peer_snapshot(self, max_age_seconds: float = 1.0) -> list:
        """Get cached peer snapshot to reduce lock acquisitions.

        Jan 29, 2026: Implementation moved from P2POrchestrator.

        Returns cached copy if < max_age_seconds old, otherwise takes new snapshot.

        Args:
            max_age_seconds: Maximum age of cached snapshot before refreshing (default 1.0s)

        Returns:
            List of peer NodeInfo objects (may be up to max_age_seconds stale)
        """
        now = time.time()

        if self._peer_snapshot_cache is not None and (now - self._peer_snapshot_cache_time) < max_age_seconds:
            return self._peer_snapshot_cache

        # Get fresh snapshot from P2P
        peer_snapshot = getattr(self._p2p, "_peer_snapshot", None)
        if peer_snapshot is None:
            return []

        snapshot = list(peer_snapshot.get_snapshot().values())
        self._peer_snapshot_cache = snapshot
        self._peer_snapshot_cache_time = now
        return snapshot

    def get_peer_count(self) -> tuple[int, int]:
        """Get total and alive peer counts.

        Returns:
            Tuple of (total_peers, alive_peers)
        """
        peer_snapshot = getattr(self._p2p, "_peer_snapshot", None)
        if peer_snapshot is None:
            return 0, 0

        snapshot = peer_snapshot.get_snapshot()
        total = len(snapshot)
        alive = sum(1 for p in snapshot.values() if p.is_alive())
        return total, alive

    # =========================================================================
    # SWIM Integration
    # =========================================================================

    def on_swim_member_alive(self, member_id: str) -> None:
        """Handle SWIM member becoming alive - sync to gossip layer.

        Jan 29, 2026: Implementation moved from P2POrchestrator.

        When SWIM detects a member is alive (via ping/ack or indirect probe),
        this callback syncs the state to the HTTP gossip layer by:
        1. Updating the peer's last_heartbeat timestamp
        2. Clearing any retired status

        Args:
            member_id: SWIM member identifier (usually "IP:7947")
        """
        self._log_info(f"[SWIM->Gossip] Member {member_id} ALIVE")

        # Extract host from member_id (format: "IP:7947")
        host = member_id.rsplit(":", 1)[0] if ":" in member_id else member_id

        # Get peers lock and peers dict from P2P
        peers_lock = getattr(self._p2p, "peers_lock", None)
        peers = getattr(self._p2p, "peers", {})

        if peers_lock is None:
            return

        with peers_lock:
            for node_id, peer in peers.items():
                peer_host = getattr(peer, "host", "")
                peer_tailscale = getattr(peer, "tailscale_ip", "")
                if peer_host == host or peer_tailscale == host:
                    peer.last_heartbeat = time.time()
                    if getattr(peer, "retired", False):
                        peer.retired = False
                        self._log_info(f"[SWIM->Gossip] Unretired peer {node_id} via SWIM alive")
                    break

    def on_swim_member_failed(self, member_id: str) -> None:
        """Handle SWIM member failure - mark as suspect in gossip layer.

        Jan 29, 2026: Implementation moved from P2POrchestrator.

        When SWIM detects a member has failed (via suspicion timeout),
        this callback records the failure in the health tracker.

        Note: This does NOT immediately retire the peer - the gossip layer
        uses its own timeout for final retirement decisions.

        Args:
            member_id: SWIM member identifier (usually "IP:7947")
        """
        self._log_warning(f"[SWIM->Gossip] Member {member_id} FAILED")

        host = member_id.rsplit(":", 1)[0] if ":" in member_id else member_id

        # Record failure in gossip health tracker if available
        gossip_health_tracker = getattr(self._p2p, "_gossip_health_tracker", None)
        if gossip_health_tracker is None:
            return

        peers_lock = getattr(self._p2p, "peers_lock", None)
        peers = getattr(self._p2p, "peers", {})

        if peers_lock is None:
            return

        with peers_lock:
            for node_id, peer in peers.items():
                peer_host = getattr(peer, "host", "")
                if peer_host == host:
                    gossip_health_tracker.record_gossip_failure(node_id)
                    self._log_info(f"[SWIM->Gossip] Recorded failure for {node_id}")
                    break

    # =========================================================================
    # Local IP Management
    # =========================================================================

    def get_local_ips(self) -> set[str]:
        """Get cached local IP addresses.

        Jan 29, 2026: Wrapper for _cache_local_ips() with caching.

        Returns:
            Set of local IP addresses.
        """
        if self._local_ips_cache is not None:
            return self._local_ips_cache

        # Delegate to P2P's implementation if available
        if hasattr(self._p2p, "_cache_local_ips"):
            self._local_ips_cache = self._p2p._cache_local_ips()
            return self._local_ips_cache

        # Fallback: minimal implementation
        return self._discover_local_ips()

    def _discover_local_ips(self) -> set[str]:
        """Discover local IP addresses.

        Returns:
            Set of local IP addresses.
        """
        import socket
        import subprocess

        local_ips: set[str] = set()

        # Method 1: Hostname resolution
        try:
            hostname = socket.gethostname()
            local_ips.add(socket.gethostbyname(hostname))
        except (socket.error, OSError):
            pass

        # Method 2: getaddrinfo for all local addresses
        try:
            hostname = socket.gethostname()
            for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
                local_ips.add(info[4][0])
        except (socket.error, OSError):
            pass

        # Method 3: Connect to external address to find default route IP
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                local_ips.add(s.getsockname()[0])
        except (socket.error, OSError):
            pass

        # Method 4: ifconfig/ip command parsing (Unix only)
        try:
            result = subprocess.run(
                ["ip", "addr"], capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                for line in result.stdout.split("\n"):
                    if "inet " in line:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            ip = parts[1].split("/")[0]
                            local_ips.add(ip)
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass

        self._local_ips_cache = local_ips
        return local_ips

    def is_local_ip(self, ip: str) -> bool:
        """Check if an IP address is local to this node.

        Args:
            ip: IP address to check.

        Returns:
            True if the IP is local.
        """
        return ip in self.get_local_ips()

    # =========================================================================
    # Network Partition Detection
    # =========================================================================

    def detect_network_partition(self) -> bool:
        """Detect if we're in a network partition (>50% peers unreachable via primary IP).

        Jan 29, 2026: Implementation moved from P2POrchestrator._detect_network_partition().

        Used to trigger Tailscale-first connectivity mode when the public network
        is fragmented but mesh connectivity remains intact.

        Returns:
            True if partition detected (majority of peers unreachable)
        """
        # Get peer snapshot from P2P
        peer_snapshot = getattr(self._p2p, "_peer_snapshot", None)
        if peer_snapshot is None:
            return False

        node_id = getattr(self._p2p, "node_id", "")
        peers_snapshot = [
            p for p in peer_snapshot.get_snapshot().values()
            if p.node_id != node_id
        ]

        if len(peers_snapshot) < 2:
            return False

        # Count peers with recent heartbeat failures
        # Use jittered timeout if available
        now = time.time()
        jittered_timeout = 90.0  # Default timeout
        if hasattr(self._p2p, "_get_cached_jittered_timeout"):
            jittered_timeout = self._p2p._get_cached_jittered_timeout()

        unreachable = 0
        for peer in peers_snapshot:
            if peer.consecutive_failures >= 3 or (now - peer.last_heartbeat > jittered_timeout):
                unreachable += 1

        partition_ratio = unreachable / len(peers_snapshot)
        if partition_ratio > 0.5:
            self._log_info(
                f"Network partition detected: {unreachable}/{len(peers_snapshot)} "
                f"peers unreachable ({partition_ratio:.0%})"
            )
            return True
        return False

    # =========================================================================
    # Voter Management
    # =========================================================================

    def get_eligible_voters(self) -> list[str]:
        """Get list of nodes eligible to be voters (GPU nodes with good health).

        Jan 29, 2026: Implementation moved from P2POrchestrator._get_eligible_voters().

        Returns:
            List of node IDs that are eligible to vote.
        """
        import time

        # Import constants - do it here to avoid circular imports at module level
        try:
            from scripts.p2p.constants import (
                VOTER_PROMOTION_UPTIME,
                VOTER_DEMOTION_FAILURES,
            )
        except ImportError:
            VOTER_PROMOTION_UPTIME = 300  # 5 minutes default
            VOTER_DEMOTION_FAILURES = 5

        # Get peer snapshot from P2P
        peer_snapshot = getattr(self._p2p, "_peer_snapshot", None)
        if peer_snapshot is None:
            return list(getattr(self._p2p, "voter_node_ids", []))

        peers = peer_snapshot.get_snapshot()
        eligible = []
        now = time.time()
        node_id = getattr(self._p2p, "node_id", "")

        for peer_id, peer in peers.items():
            # Skip retired or NAT-blocked without relay
            if getattr(peer, "retired", False):
                continue

            # Must be alive
            if not peer.is_alive():
                continue

            # Must have GPU (CUDA or MPS)
            has_gpu = getattr(peer, "has_gpu", False)
            gpu_name = str(getattr(peer, "gpu_name", "") or "")
            if not has_gpu and "GH200" not in gpu_name and "H100" not in gpu_name and "A10" not in gpu_name and "aws" not in peer_id.lower():
                continue

            # Must have been up for minimum time
            first_seen = getattr(peer, "first_seen", 0) or peer.last_heartbeat
            if now - first_seen < VOTER_PROMOTION_UPTIME:
                continue

            # Check health score (response rate)
            failures = getattr(peer, "consecutive_failures", 0)
            if failures >= VOTER_DEMOTION_FAILURES:
                continue

            eligible.append(peer_id)

        # Always include self if we have GPU
        if node_id and node_id not in eligible:
            self_gpu = getattr(self._p2p, "has_gpu", False)
            if self_gpu or "aws" in node_id.lower() or "lambda" in node_id.lower():
                eligible.append(node_id)

        return sorted(eligible)

    def get_voter_count(self) -> tuple[int, int]:
        """Get total and alive voter counts.

        Returns:
            Tuple of (total_voters, alive_voters)
        """
        voter_ids = getattr(self._p2p, "voter_node_ids", [])
        if not voter_ids:
            return 0, 0

        total = len(voter_ids)
        alive = 0

        if hasattr(self._p2p, "_count_alive_voters"):
            alive = self._p2p._count_alive_voters()
        else:
            # Fallback: count manually
            peer_snapshot = getattr(self._p2p, "_peer_snapshot", None)
            if peer_snapshot is not None:
                snapshot = peer_snapshot.get_snapshot()
                for voter_id in voter_ids:
                    peer = snapshot.get(voter_id)
                    if peer is not None and peer.is_alive():
                        alive += 1

        return total, alive

    def manage_dynamic_voters(self) -> bool:
        """Manage dynamic voter pool - promote/demote voters as needed.

        Jan 29, 2026: Implementation moved from P2POrchestrator._manage_dynamic_voters().

        Returns:
            True if voter set was changed.
        """
        import os

        # Import constants - do it here to avoid circular imports at module level
        try:
            from scripts.p2p.constants import (
                DYNAMIC_VOTER_ENABLED,
                DYNAMIC_VOTER_TARGET,
                VOTER_DEMOTION_FAILURES,
                VOTER_MIN_QUORUM,
            )
        except ImportError:
            self._log_warning("Cannot manage dynamic voters: constants not available")
            return False

        if not DYNAMIC_VOTER_ENABLED:
            return False

        # Don't override env-configured voters
        if (os.environ.get("RINGRIFT_P2P_VOTERS") or "").strip():
            return False

        current_voters = list(getattr(self._p2p, "voter_node_ids", []) or [])
        eligible = self.get_eligible_voters()

        # Get peer snapshot for health checks
        peer_snapshot = getattr(self._p2p, "_peer_snapshot", None)
        if peer_snapshot is None:
            return False

        peers = peer_snapshot.get_snapshot()
        node_id = getattr(self._p2p, "node_id", "")

        healthy_voters = []
        unhealthy_voters = []

        for voter_id in current_voters:
            if voter_id == node_id:
                healthy_voters.append(voter_id)
                continue
            peer = peers.get(voter_id)
            if peer and peer.is_alive():
                failures = getattr(peer, "consecutive_failures", 0)
                if failures < VOTER_DEMOTION_FAILURES:
                    healthy_voters.append(voter_id)
                else:
                    unhealthy_voters.append(voter_id)
            else:
                unhealthy_voters.append(voter_id)

        changed = False
        new_voters = healthy_voters.copy()

        # Demote unhealthy voters
        if unhealthy_voters:
            self._log_info(f"Dynamic voters: demoting unhealthy voters: {unhealthy_voters}")
            changed = True

        # Promote new voters if below target
        if len(new_voters) < DYNAMIC_VOTER_TARGET:
            candidates = [n for n in eligible if n not in new_voters]
            # Sort by reliability (fewer failures = better)
            candidates.sort(
                key=lambda n: getattr(peers.get(n), "consecutive_failures", 0) if peers.get(n) else 999
            )

            needed = DYNAMIC_VOTER_TARGET - len(new_voters)
            for candidate in candidates[:needed]:
                new_voters.append(candidate)
                self._log_info(f"Dynamic voters: promoting {candidate} to voter")
                changed = True

        if changed and new_voters:
            new_voters = sorted(set(new_voters))
            self._p2p.voter_node_ids = new_voters
            # SIMPLIFIED QUORUM: Fixed at 3 voters (or less if fewer voters exist)
            self._p2p.voter_quorum_size = min(VOTER_MIN_QUORUM, len(new_voters))
            self._p2p.voter_config_source = "dynamic"
            print(
                f"[P2P] Dynamic voter set updated: {len(new_voters)} voters, "
                f"quorum={self._p2p.voter_quorum_size} ({', '.join(new_voters)})"
            )
            return True

        return False

    # =========================================================================
    # Address Collection
    # =========================================================================

    def collect_all_addresses(
        self,
        include_swim: bool = True,
        include_http: bool = True,
        include_ssh: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Collect all known addresses for peers across transports.

        Jan 29, 2026: Wrapper for P2POrchestrator's address collection.

        Args:
            include_swim: Include SWIM protocol addresses
            include_http: Include HTTP service addresses
            include_ssh: Include SSH transport addresses

        Returns:
            Dict mapping node_id to address info dict.
        """
        if hasattr(self._p2p, "_collect_all_addresses"):
            return self._p2p._collect_all_addresses(
                include_swim=include_swim,
                include_http=include_http,
                include_ssh=include_ssh,
            )
        return {}

    # =========================================================================
    # Host Online/Offline Events
    # =========================================================================

    def emit_host_online_sync(self, node_id: str, capabilities: list[str] | None = None) -> None:
        """Sync version of emit_host_online for non-async contexts.

        Jan 29, 2026: Implementation moved from P2POrchestrator._emit_host_online_sync().

        Args:
            node_id: The node ID that came online.
            capabilities: Optional list of capabilities for the node.
        """
        try:
            from app.distributed.data_events import DataEventType
            from app.coordination.event_emission_helpers import safe_emit_event

            # Use lock-free snapshot to prevent race conditions
            peer_snapshot = getattr(self._p2p, "_peer_snapshot", None)
            peer_info = peer_snapshot.get_snapshot().get(node_id) if peer_snapshot else None

            safe_emit_event(
                DataEventType.HOST_ONLINE,
                {
                    "node_id": node_id,
                    "host": getattr(peer_info, "host", "") if peer_info else "",
                    "port": getattr(peer_info, "port", 0) if peer_info else 0,
                    "has_gpu": getattr(peer_info, "has_gpu", False) if peer_info else False,
                    "gpu_name": getattr(peer_info, "gpu_name", "") if peer_info else "",
                    "capabilities": capabilities or [],
                    "source": "peer_recovery_sync",
                },
                context="peer_network_orchestrator",
                source="peer_recovery_sync",
            )
            self._log_debug(f"Emitted HOST_ONLINE (sync) for peer: {node_id}")
        except ImportError:
            pass
        except Exception as e:  # noqa: BLE001
            self._log_debug(f"Failed to emit HOST_ONLINE (sync) for {node_id}: {e}")

    # =========================================================================
    # SWIM/Raft Protocol Status
    # =========================================================================

    def get_swim_raft_status(self) -> dict[str, Any]:
        """Get SWIM/Raft protocol status summary.

        Jan 29, 2026: Implementation moved from P2POrchestrator._get_swim_raft_status().

        Returns status of the new P2P protocols (Phase 5, Dec 26, 2025):
        - SWIM: Gossip-based membership with 5s failure detection
        - Raft: Replicated work queue with sub-second failover

        These protocols are enabled via feature flags and provide
        gradual migration from HTTP/Bully to SWIM/Raft.

        Returns:
            Dict with protocol status details.
        """
        try:
            from scripts.p2p.constants import (
                SWIM_ENABLED, RAFT_ENABLED, MEMBERSHIP_MODE, CONSENSUS_MODE
            )
        except ImportError:
            SWIM_ENABLED = False
            RAFT_ENABLED = False
            MEMBERSHIP_MODE = "http"
            CONSENSUS_MODE = "bully"

        # Check SWIM status
        swim_status: dict[str, Any] = {
            "enabled": SWIM_ENABLED,
            "available": False,
            "started": getattr(self._p2p, "_swim_started", False),
            "alive_count": 0,
        }
        try:
            from app.p2p.swim_adapter import SWIM_AVAILABLE
            swim_status["available"] = SWIM_AVAILABLE

            # Get membership summary if SWIM is active
            if hasattr(self._p2p, "get_swim_membership_summary"):
                summary = self._p2p.get_swim_membership_summary()
                swim_status.update({
                    "started": summary.get("swim_started", False),
                    "alive_count": summary.get("swim", {}).get("alive", 0),
                    "suspected_count": summary.get("swim", {}).get("suspected", 0),
                    "failed_count": summary.get("swim", {}).get("failed", 0),
                })
        except ImportError:
            pass
        except Exception as e:  # noqa: BLE001
            swim_status["error"] = str(e)

        # Check Raft status
        raft_status: dict[str, Any] = {
            "enabled": RAFT_ENABLED,
            "available": False,
            "initialized": getattr(self._p2p, "_raft_initialized", False),
            "is_leader": False,
        }
        try:
            from scripts.p2p.consensus_mixin import PYSYNCOBJ_AVAILABLE
            raft_status["available"] = PYSYNCOBJ_AVAILABLE

            # Get Raft consensus status if available
            if hasattr(self._p2p, "get_raft_status"):
                raft_info = self._p2p.get_raft_status()
                raft_status.update({
                    "initialized": raft_info.get("raft_initialized", False),
                    "is_leader": raft_info.get("is_raft_leader", False),
                    "leader_address": raft_info.get("raft_leader", ""),
                    "should_use_raft": raft_info.get("should_use_raft", False),
                })
                if "work_queue_status" in raft_info:
                    wq = raft_info["work_queue_status"]
                    raft_status["work_queue"] = {
                        "pending": wq.get("by_status", {}).get("pending", 0),
                        "claimed": wq.get("by_status", {}).get("claimed", 0),
                        "completed": wq.get("by_status", {}).get("completed", 0),
                    }
        except ImportError:
            pass
        except Exception as e:  # noqa: BLE001
            raft_status["error"] = str(e)

        return {
            "membership_mode": MEMBERSHIP_MODE,
            "consensus_mode": CONSENSUS_MODE,
            "swim": swim_status,
            "raft": raft_status,
            "hybrid_status": {
                "swim_fallback_active": not swim_status.get("started", False) and MEMBERSHIP_MODE != "http",
                "raft_fallback_active": not raft_status.get("initialized", False) and CONSENSUS_MODE != "bully",
            },
        }

    # =========================================================================
    # Self Registration
    # =========================================================================

    def register_self_in_peers(self) -> None:
        """Register this node in the peers dict.

        Jan 29, 2026: Implementation moved from P2POrchestrator._register_self_in_peers().

        Jan 5, 2026: Ensures the leader (and any node) is visible in self.peers
        for components that iterate over peers directly. This fixes an issue
        where the leader was not in its own peers dict after becoming leader.

        This is idempotent - calling multiple times is safe.
        """
        import asyncio

        # Update self_info first
        # Feb 2026: Skip synchronous subprocess calls in register_self_in_peers
        # since this is called from sync context. The async version updates
        # self_info periodically via heartbeat_manager anyway.
        pass  # self_info is kept current by _update_self_info_async() in heartbeat loop

        node_id = getattr(self._p2p, "node_id", "")
        self_info = getattr(self._p2p, "self_info", None)
        peers_lock = getattr(self._p2p, "peers_lock", None)
        peers = getattr(self._p2p, "peers", {})

        was_present = False
        if peers_lock is not None and self_info is not None:
            with peers_lock:
                was_present = node_id in peers
                peers[node_id] = self_info
                if not was_present:
                    self._log_info(f"Registered self in peers: {node_id}")

        # Sync to lock-free snapshot
        if hasattr(self._p2p, "_sync_peer_snapshot"):
            self._p2p._sync_peer_snapshot()

        # Emit HOST_ONLINE if this is first registration
        if not was_present:
            try:
                safe_create_task(self._emit_host_online_for_self(), name="peer-network-emit-host-online-self")
            except RuntimeError:
                # No event loop running
                pass

    async def _emit_host_online_for_self(self) -> None:
        """Emit HOST_ONLINE event for self-registration."""
        try:
            from app.distributed.data_events import DataEventType
            from app.coordination.event_emission_helpers import safe_emit_event

            node_id = getattr(self._p2p, "node_id", "")
            self_info = getattr(self._p2p, "self_info", None)
            if self_info is None:
                return

            safe_emit_event(
                DataEventType.HOST_ONLINE,
                {
                    "node_id": node_id,
                    "host": getattr(self_info, "host", ""),
                    "port": getattr(self_info, "port", 0),
                    "has_gpu": getattr(self_info, "has_gpu", False),
                    "gpu_name": getattr(self_info, "gpu_name", ""),
                    "capabilities": list(self_info.capabilities) if getattr(self_info, "capabilities", None) else [],
                    "source": "leader_self_registration",
                },
                context="peer_network_orchestrator",
                source="leader_self_registration",
            )
            self._log_debug(f"Emitted HOST_ONLINE for self: {node_id}")
        except ImportError:
            pass
        except Exception as e:  # noqa: BLE001
            self._log_debug(f"Failed to emit HOST_ONLINE: {e}")

    # =========================================================================
    # Peer Deduplication
    # =========================================================================

    def deduplicate_peers(self) -> int:
        """Periodic deduplication of peers dict.

        Jan 29, 2026: Implementation moved from P2POrchestrator._deduplicate_peers().

        Dec 29, 2025: Scans for any duplicate entries that may have been
        created before deduplication was implemented, and merges them.

        Jan 13, 2026: Now actually removes duplicates instead of just logging.
        Keeps the most recently active node per IP (by last_heartbeat).

        Returns:
            Number of duplicates removed
        """
        removed = 0
        node_id = getattr(self._p2p, "node_id", "")
        peers_lock = getattr(self._p2p, "peers_lock", None)
        peers = getattr(self._p2p, "peers", {})

        if peers_lock is None:
            return 0

        with peers_lock:
            # Build IP -> node_id mapping to detect duplicates
            ip_to_nodes: dict[str, list[str]] = {}
            for peer_id, peer in peers.items():
                # Skip self
                if peer_id == node_id:
                    continue
                # Prefer reported_host (Tailscale IPv6) for dedup - most stable identifier
                dedup_key = getattr(peer, "reported_host", None) or getattr(peer, "effective_host", None) or getattr(peer, "host", None)
                if dedup_key and dedup_key not in ("127.0.0.1", ""):
                    ip_to_nodes.setdefault(dedup_key, []).append(peer_id)

            # Find IPs shared by multiple node_ids (duplicates)
            nodes_to_remove: set[str] = set()
            for ip, node_ids in ip_to_nodes.items():
                if len(node_ids) <= 1:
                    continue

                # Multiple nodes claim the same IP - keep the freshest one
                node_freshness = []
                for nid in node_ids:
                    peer = peers.get(nid)
                    if peer:
                        freshness = getattr(peer, "last_heartbeat", 0) or getattr(peer, "last_seen", 0) or 0
                        node_freshness.append((nid, freshness))

                if not node_freshness:
                    continue

                # Sort by freshness (most recent first)
                node_freshness.sort(key=lambda x: x[1], reverse=True)
                keeper = node_freshness[0][0]
                stale = [nid for nid, _ in node_freshness[1:]]

                if stale:
                    self._log_info(
                        f"IP {ip}: keeping {keeper} (freshest), "
                        f"removing {len(stale)} stale entries: {stale}"
                    )
                    nodes_to_remove.update(stale)

            # Actually remove the duplicate nodes
            for peer_id in nodes_to_remove:
                if peer_id in peers:
                    del peers[peer_id]
                    removed += 1
                    self._log_info(f"Removed duplicate peer: {peer_id}")

        if removed > 0:
            self._log_info(f"Removed {removed} duplicate peer entries")

        return removed

    # =========================================================================
    # Local IP Caching
    # =========================================================================

    def cache_local_ips(self) -> set[str]:
        """Cache all local IPs at startup to avoid DNS blocking in health endpoints.

        Jan 29, 2026: Implementation moved from P2POrchestrator._cache_local_ips().

        Jan 26, 2026: Called once at initialization and cached.
        This eliminates per-request DNS lookups that were blocking Lambda health endpoints.

        Returns:
            Set of local IP addresses.
        """
        import os
        import socket
        import subprocess

        local_ips: set[str] = set()

        # Method 1: Hostname resolution
        try:
            hostname = socket.gethostname()
            for addr in socket.getaddrinfo(hostname, None):
                local_ips.add(addr[4][0])
        except (socket.gaierror, socket.herror, OSError, UnicodeError):
            pass

        # Method 2: Localhost variations
        try:
            for addr in socket.getaddrinfo("localhost", None):
                local_ips.add(addr[4][0])
        except (socket.gaierror, socket.herror, OSError):
            pass

        # Method 3: Subprocess fallback for containers
        try:
            result = subprocess.run(
                ["hostname", "-I"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                for ip in result.stdout.strip().split():
                    local_ips.add(ip)
        except Exception:  # noqa: BLE001
            pass

        # Method 4: Add advertise_host if configured
        advertise_host = os.environ.get("RINGRIFT_ADVERTISE_HOST", "").strip()
        if advertise_host:
            local_ips.add(advertise_host)

        # Method 5: Add Tailscale IP from environment
        ts_ip = os.environ.get("TAILSCALE_IP", "").strip()
        if ts_ip:
            local_ips.add(ts_ip)

        return local_ips

    # =========================================================================
    # Dead Peer Detection and Lifecycle
    # =========================================================================

    async def check_dead_peers_async(self) -> None:
        """Check for peers that have stopped responding (async version).

        Jan 29, 2026: Extracted from P2POrchestrator._check_dead_peers_async().

        This version uses NonBlockingAsyncLockWrapper to avoid blocking the
        event loop when acquiring the peers_lock.

        January 12, 2026: Refactored to move event emissions outside the lock
        to prevent deadlock risk when event handlers need the same lock.

        January 19, 2026: Added rate limiting (PEER_DEATH_RATE_LIMIT) to prevent
        cascade failures. When 5+ nodes are busy, ALL nodes would mark ALL of them
        dead simultaneously, causing gossip storms and further instability.
        Now max PEER_DEATH_RATE_LIMIT peers can be retired per check cycle.
        """
        # Import constants lazily to avoid circular imports
        try:
            from scripts.p2p.config.p2p_constants import (
                PEER_DEATH_RATE_LIMIT,
                PEER_PURGE_AFTER_SECONDS,
                PEER_RETIRE_AFTER_SECONDS,
                PEER_TIMEOUT,
                PROVISIONAL_LEADER_INITIAL_PROBABILITY,
            )
        except ImportError:
            PEER_DEATH_RATE_LIMIT = 3
            PEER_PURGE_AFTER_SECONDS = 3600
            PEER_RETIRE_AFTER_SECONDS = 300
            PEER_TIMEOUT = 60
            PROVISIONAL_LEADER_INITIAL_PROBABILITY = 0.05

        try:
            from scripts.p2p.lock_utils import NonBlockingAsyncLockWrapper
        except ImportError:
            # Fallback: use a simple async context manager
            from contextlib import asynccontextmanager

            @asynccontextmanager
            async def NonBlockingAsyncLockWrapper(lock, name="", timeout=5.0):
                lock.acquire()
                try:
                    yield
                finally:
                    lock.release()

        p2p = self._p2p
        now = time.time()
        dead_peers: list[str] = []
        peers_to_purge: list[str] = []

        # Jan 12, 2026: Collect event data inside lock, emit outside
        # This prevents deadlocks when event handlers need peers_lock
        retired_peers: list[tuple[str, float | None, float]] = []  # (node_id, last_hb, dead_for)
        recovered_peers: list[tuple[str, list[str]]] = []  # (node_id, capabilities)

        # Jan 19, 2026: Track candidates for retirement with their dead_for time
        # so we can sort by longest-dead and rate-limit retirements
        retirement_candidates: list[tuple[str, float, float | None]] = []  # (node_id, dead_for, last_hb)

        async with NonBlockingAsyncLockWrapper(p2p.peers_lock, "peers_lock", timeout=5.0):
            for node_id, info in p2p.peers.items():
                if not info.is_alive() and node_id != p2p.node_id:
                    dead_peers.append(node_id)
                    # Check if peer should be retired (long-dead)
                    try:
                        dead_for = now - float(getattr(info, "last_heartbeat", 0.0) or 0.0)
                    except (ValueError, AttributeError):
                        dead_for = float("inf")
                    if not getattr(info, "retired", False) and dead_for >= PEER_RETIRE_AFTER_SECONDS:
                        # Jan 19, 2026: Collect candidates instead of immediately retiring
                        last_hb = getattr(info, "last_heartbeat", None)
                        retirement_candidates.append((node_id, dead_for, last_hb))
                elif info.is_alive() and getattr(info, "retired", False):
                    # Peer came back: clear retirement and remove from dead tracking.
                    info.retired = False
                    info.retired_at = 0.0
                    # Jan 20, 2026: Clear cooldown on recovery
                    cooldown_mgr = getattr(p2p, "_cooldown_manager", None)
                    if cooldown_mgr:
                        cooldown_mgr.clear_cooldown(node_id)
                    else:
                        dead_ts = getattr(p2p, "_dead_peer_timestamps", {})
                        dead_ts.pop(node_id, None)
                    # Collect data for event emission outside lock
                    caps: list[str] = []
                    if hasattr(info, "gpu_type") and info.gpu_type:
                        caps.append(f"gpu:{info.gpu_type}")
                    recovered_peers.append((node_id, caps))
                    logger.info(f"Peer {node_id} recovered from retirement")

                    # Jan 21, 2026: Track state transition for diagnostics
                    # Jan 22, 2026: Use record_recovery() to clear SUSPECTED state
                    peer_tracker = getattr(p2p, "_peer_state_tracker", None)
                    if peer_tracker:
                        try:
                            peer_tracker.record_recovery(
                                node_id=node_id,
                                details={"recovery_type": "retirement_cleared"},
                            )
                        except Exception:
                            pass  # Graceful degradation

            for node_id in dead_peers:
                info = p2p.peers.get(node_id)
                if info and getattr(info, "retired", False):
                    continue
                logger.info(f"Peer {node_id} is dead (no heartbeat for {PEER_TIMEOUT}s)")

            # Auto-purge very old retired peers
            for node_id, info in p2p.peers.items():
                if getattr(info, "retired", False):
                    retired_at = getattr(info, "retired_at", 0.0) or 0.0
                    if retired_at > 0 and (now - retired_at) >= PEER_PURGE_AFTER_SECONDS:
                        peers_to_purge.append(node_id)

            for node_id in peers_to_purge:
                del p2p.peers[node_id]
                logger.info(f"Auto-purged stale peer: {node_id} (retired for >{PEER_PURGE_AFTER_SECONDS}s)")

            # December 2025: Emit cluster health event if state changed
            # This enables pipeline coordination to pause/resume based on cluster health
            final_alive_count = sum(
                1 for p in p2p.peers.values()
                if p.is_alive() and not getattr(p, "retired", False)
            )
            final_node_count = len([
                p for p in p2p.peers.values()
                if not getattr(p, "retired", False)
            ])
            # Add self if not in peers
            if p2p.node_id not in p2p.peers:
                final_alive_count += 1
                final_node_count += 1
            # Dec 28, 2025: Fixed signature mismatch - pass correct parameters
            is_healthy = final_alive_count > 0
            quorum_met = p2p._has_voter_quorum() if hasattr(p2p, '_has_voter_quorum') else True
            p2p._emit_cluster_health_event_sync(is_healthy, final_alive_count, quorum_met)

            # Jan 12, 2026: Sync to lock-free snapshot after peer retirement/purge
            if hasattr(p2p, "_sync_peer_snapshot"):
                p2p._sync_peer_snapshot()

            # Capture final counts for capacity events (inside lock for consistency)
            # Jan 27, 2026: Using PeerQueryBuilder for consistent counting (Phase 3.2)
            peer_query = getattr(p2p, "_peer_query", None)
            capacity_total = len(p2p.peers)
            if peer_query:
                capacity_alive = peer_query.alive_non_retired_count(exclude_self=False).unwrap_or(0)
                capacity_gpu = peer_query.alive_gpu_count(exclude_self=False).unwrap_or(0)
                capacity_training = peer_query.training_enabled_count(exclude_self=False).unwrap_or(0)
            else:
                capacity_alive = final_alive_count
                capacity_gpu = 0
                capacity_training = 0

        # Jan 19, 2026: Apply rate limiting to peer retirements
        # Sort by longest-dead first, then only retire up to PEER_DEATH_RATE_LIMIT peers
        if retirement_candidates:
            # Sort by dead_for descending (longest-dead first)
            retirement_candidates.sort(key=lambda x: x[1], reverse=True)

            # Rate-limit: only retire the top N peers this cycle
            to_retire = retirement_candidates[:PEER_DEATH_RATE_LIMIT]
            skipped = len(retirement_candidates) - len(to_retire)

            if skipped > 0:
                logger.warning(
                    f"Rate-limiting peer retirement: retiring {len(to_retire)}/{len(retirement_candidates)} "
                    f"candidates this cycle (skipped {skipped} to prevent cascade)"
                )

            # Now actually retire these peers (need brief lock acquisition)
            async with NonBlockingAsyncLockWrapper(p2p.peers_lock, "peers_lock", timeout=5.0):
                for node_id, dead_for, last_hb in to_retire:
                    info = p2p.peers.get(node_id)
                    if info and not getattr(info, "retired", False):
                        info.retired = True
                        info.retired_at = now
                        # Jan 20, 2026: Use adaptive cooldown manager
                        cooldown_mgr = getattr(p2p, "_cooldown_manager", None)
                        if cooldown_mgr:
                            cooldown_mgr.record_death(node_id)
                        else:
                            dead_ts = getattr(p2p, "_dead_peer_timestamps", {})
                            dead_ts[node_id] = now
                        retired_peers.append((node_id, last_hb, dead_for))
                        logger.info(f"Retired peer {node_id} (dead for {dead_for:.0f}s)")

                        # Jan 25, 2026: Log timeout disagreement warning for diagnostics
                        self_info = getattr(p2p, "self_info", None)
                        my_timeout = getattr(self_info, "effective_timeout", 0.0) or 180.0 if self_info else 180.0
                        peer_timeout = getattr(info, "effective_timeout", 0.0)
                        if peer_timeout > 0:
                            ratio = peer_timeout / my_timeout if my_timeout > 0 else 1.0
                            if ratio > 1.3 or ratio < 0.7:
                                logger.warning(
                                    f"[P2P] Timeout disagreement retiring {node_id}: "
                                    f"our_timeout={my_timeout:.1f}s, their_timeout={peer_timeout:.1f}s, "
                                    f"ratio={ratio:.2f}"
                                )

                        # Jan 21, 2026: Track state transition for diagnostics
                        # Jan 22, 2026: Use record_probe_failure() for SUSPECTED grace period
                        peer_tracker = getattr(p2p, "_peer_state_tracker", None)
                        if peer_tracker:
                            try:
                                from scripts.p2p.diagnostics import DeathReason
                                peer_tracker.record_probe_failure(
                                    node_id=node_id,
                                    reason=DeathReason.HEARTBEAT_TIMEOUT,
                                    details={"dead_for": dead_for, "last_heartbeat": last_hb},
                                )
                            except Exception:
                                pass  # Graceful degradation

        # Jan 12, 2026: Emit events OUTSIDE the lock to prevent deadlocks
        # Event handlers may need to acquire peers_lock themselves
        for node_id, last_hb, dead_for in retired_peers:
            safe_create_task(p2p._emit_host_offline(node_id, "retired", last_hb), name=f"peer-network-emit-host-offline-{node_id}")
            safe_create_task(p2p._emit_node_dead(node_id, "retired", last_hb, dead_for), name=f"peer-network-emit-node-dead-{node_id}")
            safe_create_task(p2p._emit_cluster_capacity_changed(
                total_nodes=capacity_total,
                alive_nodes=capacity_alive,
                gpu_nodes=capacity_gpu,
                training_nodes=capacity_training,
                change_type="node_removed",
                change_details={"node_id": node_id, "reason": "peer_timeout"},
            ), name=f"peer-network-capacity-changed-removed-{node_id}")

        for node_id, caps in recovered_peers:
            safe_create_task(p2p._emit_host_online(node_id, caps), name=f"peer-network-emit-host-online-{node_id}")
            safe_create_task(p2p._emit_cluster_capacity_changed(
                total_nodes=capacity_total,
                alive_nodes=capacity_alive,
                gpu_nodes=capacity_gpu,
                training_nodes=capacity_training,
                change_type="node_added",
                change_details={"node_id": node_id, "reason": "peer_recovered"},
            ), name=f"peer-network-capacity-changed-added-{node_id}")

        # Clear stale leader IDs after restarts/partitions
        if p2p.leader_id and not p2p._is_leader_lease_valid():
            old_leader_id = p2p.leader_id
            is_self_leader = (old_leader_id == p2p.node_id)
            logger.info(f"Clearing stale/expired leader lease: leader_id={old_leader_id}, is_self={is_self_leader}")

            if is_self_leader:
                # Jan 2026: Our own lease expired - use ULSM for broadcast-before-mutation
                try:
                    from scripts.p2p.leadership_state_machine import TransitionReason
                    await p2p._complete_step_down_async(TransitionReason.LEASE_EXPIRED)
                except ImportError:
                    # Fallback: direct clear
                    p2p._set_leader(None, reason="stale_self_lease", save_state=False)
                    p2p.leader_lease_id = ""
                    p2p.leader_lease_expires = 0.0
                    p2p.last_lease_renewal = 0.0
            else:
                # Another node's stale lease - just clear locally, no broadcast needed
                # Jan 3, 2026: Use _set_leader() for atomic leadership assignment (Phase 4)
                p2p._set_leader(None, reason="stale_remote_lease", save_state=False)
                p2p.leader_lease_id = ""
                p2p.leader_lease_expires = 0.0
                p2p.last_lease_renewal = 0.0
                # Dec 31, 2025: Set invalidation window to prevent gossip from re-setting stale leader
                # Window = 60 seconds - enough time for election to complete
                p2p._leader_invalidation_until = time.time() + 60.0
                # Emit LEADER_LOST before starting election (Dec 2025 fix)
                await p2p._emit_leader_lost(old_leader_id, "lease_expired")
                # CRITICAL: Check quorum before starting election to prevent quorum bypass
                if getattr(p2p, "voter_node_ids", []) and not p2p._has_voter_quorum():
                    logger.warning("Skipping election after stale lease clear: no voter quorum available")
                else:
                    safe_create_task(p2p._start_election(), name="peer-network-election-lease-expired")

        # If leader is dead, start election
        if p2p.leader_id and p2p.leader_id != p2p.node_id:
            # Mar 2026: Use lock-free snapshot for read-only leader check
            _peers_ro = p2p.get_peers_ro()
            leader = _peers_ro.get(p2p.leader_id)
            peers_snapshot = [p for p in _peers_ro.values() if p.node_id != p2p.node_id]
            if leader:
                conflict_keys = p2p._endpoint_conflict_keys([p2p.self_info, *peers_snapshot])
                if not p2p._is_leader_eligible(leader, conflict_keys):
                    reason = "dead" if not leader.is_alive() else "ineligible"
                    logger.info(f"Leader {p2p.leader_id} is {reason}, starting election")
                    # Dec 2025: Emit LEADER_LOST before clearing leader_id
                    old_leader_id = p2p.leader_id
                    # Jan 3, 2026: Use _set_leader() for atomic leadership assignment (Phase 4)
                    p2p._set_leader(None, reason=f"leader_{reason}", save_state=False)
                    p2p.leader_lease_id = ""
                    p2p.leader_lease_expires = 0.0
                    p2p.last_lease_renewal = 0.0
                    # Dec 31, 2025: Set invalidation window to prevent gossip from re-setting dead leader
                    p2p._leader_invalidation_until = time.time() + 60.0
                    safe_create_task(p2p._emit_leader_lost(old_leader_id, reason), name=f"peer-network-emit-leader-lost-{reason}")
                    # CRITICAL: Check quorum before starting election to prevent quorum bypass
                    if getattr(p2p, "voter_node_ids", []) and not p2p._has_voter_quorum():
                        logger.warning(f"Skipping election after leader {reason}: no voter quorum available")
                    else:
                        safe_create_task(p2p._start_election(), name=f"peer-network-election-leader-{reason}")
            else:
                # Dec 31, 2025: Leader not in peers dict - unknown/unreachable leader
                # This can happen if leader gossip propagated but peer discovery hasn't caught up
                # Clear the leader and allow election
                logger.warning(f"Leader {p2p.leader_id} not found in peers dict, clearing stale leader")
                old_leader_id = p2p.leader_id
                # Jan 3, 2026: Use _set_leader() for atomic leadership assignment (Phase 4)
                p2p._set_leader(None, reason="leader_unknown_peer", save_state=False)
                p2p.leader_lease_id = ""
                p2p.leader_lease_expires = 0.0
                p2p.last_lease_renewal = 0.0
                p2p._leader_invalidation_until = time.time() + 60.0
                safe_create_task(p2p._emit_leader_lost(old_leader_id, "unknown_peer"), name="peer-network-emit-leader-lost-unknown-peer")

        # If we're leaderless, periodically retry elections with adaptive backoff
        # December 29, 2025: Improved backoff to start faster then slow down
        if not p2p.leader_id and not p2p.election_in_progress:
            now_ts = time.time()
            retry_count = int(getattr(p2p, "_election_retry_count", 0) or 0)
            # Adaptive backoff: 15s, 30s, 60s, 90s (capped)
            backoff_intervals = [15, 30, 60, 90]
            backoff_seconds = backoff_intervals[min(retry_count, len(backoff_intervals) - 1)]
            last_attempt = float(getattr(p2p, "last_election_attempt", 0.0) or 0.0)
            if now_ts - last_attempt >= backoff_seconds:
                p2p.last_election_attempt = now_ts
                p2p._election_retry_count = retry_count + 1
                # CRITICAL: Check quorum before starting election to prevent quorum bypass
                if getattr(p2p, "voter_node_ids", []) and not p2p._has_voter_quorum():
                    logger.warning(f"Skipping periodic election retry {retry_count + 1}: no voter quorum available")
                    # Jan 1, 2026: Check probabilistic fallback leadership when quorum unavailable
                    # This prevents indefinite cluster stalls when voters are unreachable
                    safe_create_task(p2p._check_probabilistic_leadership(now_ts), name="peer-network-probabilistic-leadership")
                else:
                    logger.info(f"Triggering election retry {retry_count + 1} after {backoff_seconds}s leaderless")
                    safe_create_task(p2p._start_election(), name="peer-network-election-periodic-retry")
        elif p2p.leader_id:
            # Reset retry count when we have a leader
            p2p._election_retry_count = 0
            # Jan 1, 2026: Reset probabilistic claim probability when we have a leader
            p2p._provisional_claim_probability = PROVISIONAL_LEADER_INITIAL_PROBABILITY

    # =========================================================================
    # Network Health Methods (January 29, 2026)
    # Cross-verification of P2P vs Tailscale connectivity
    # =========================================================================

    async def get_tailscale_status(self) -> dict[str, bool]:
        """Query Tailscale status and return peer online status.

        Jan 29, 2026: Implementation moved from P2POrchestrator._get_tailscale_status().

        Returns:
            Dict mapping Tailscale IP to online status {ip: is_online}
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                "tailscale",
                "status",
                "--json",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=10.0,
            )

            if proc.returncode != 0:
                logger.debug(f"Tailscale status failed: {stderr.decode()[:100]}")
                return {}

            data = json.loads(stdout.decode())

            # Extract peer IPs and online status
            result: dict[str, bool] = {}
            for peer_key, peer_data in data.get("Peer", {}).items():
                is_online = peer_data.get("Online", False)
                # Extract Tailscale IPs
                for ip in peer_data.get("TailscaleIPs", []):
                    result[ip] = is_online

            return result

        except asyncio.TimeoutError:
            logger.debug("Tailscale status timed out")
            return {}
        except json.JSONDecodeError as e:
            logger.debug(f"Failed to parse Tailscale status JSON: {e}")
            return {}
        except FileNotFoundError:
            logger.debug("Tailscale command not found")
            return {}
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Error querying Tailscale status: {e}")
            return {}

    def disable_tailscale_priority(self) -> None:
        """Disable Tailscale-first mode when connectivity recovers.

        Jan 29, 2026: Implementation moved from P2POrchestrator._disable_tailscale_priority().
        """
        p2p = self._p2p
        if getattr(p2p, "_tailscale_priority", False):
            self._log_info("Disabling Tailscale-priority mode (connectivity recovered)")
            p2p._tailscale_priority = False

    def enable_tailscale_priority(self) -> None:
        """Enable Tailscale-first mode when HTTP connectivity is poor.

        Jan 29, 2026: Implementation moved from P2POrchestrator._enable_tailscale_priority().
        """
        p2p = self._p2p
        if not getattr(p2p, "_tailscale_priority", False):
            self._log_info("Enabling Tailscale-priority mode (HTTP connectivity issues)")
            p2p._tailscale_priority = True

    def get_tailscale_priority_mode(self) -> bool:
        """Check if Tailscale-priority mode is enabled.

        Jan 29, 2026: Implementation moved from P2POrchestrator._get_tailscale_priority_mode().
        """
        return getattr(self._p2p, "_tailscale_priority", False)

    def resolve_raft_address_to_node_id(self, raft_address: str) -> str | None:
        """Resolve a Raft address (ip:port) to a node_id.

        Jan 29, 2026: Implementation moved from P2POrchestrator._resolve_raft_address_to_node_id().

        Args:
            raft_address: The Raft address in "ip:port" format

        Returns:
            The node_id if found, or None if not resolvable
        """
        p2p = self._p2p
        try:
            # Parse the address
            ip, port_str = raft_address.rsplit(":", 1)

            # First, check if this is our own address
            if ip in (p2p.advertise_host, p2p.public_host, getattr(p2p, 'tailscale_ip', None)):
                return p2p.node_id

            # Check our IP-to-node mapping
            if hasattr(p2p, '_ip_to_node_map') and ip in p2p._ip_to_node_map:
                return p2p._ip_to_node_map[ip]

            # Check peer list for matching IP
            # Feb 2026: Use lock-free snapshot instead of peers_lock
            peers_ro = p2p.get_peers_ro()
            for node_id, peer_info in peers_ro.items():
                peer_host = getattr(peer_info, 'host', '') or ''
                peer_tailscale = getattr(peer_info, 'tailscale_ip', '') or ''
                if ip in (peer_host, peer_tailscale):
                    return node_id

            # Fallback: Check cluster config
            try:
                from app.config.cluster_config import get_cluster_nodes
                for node in get_cluster_nodes():
                    node_ip = getattr(node, 'tailscale_ip', '') or getattr(node, 'ssh_host', '')
                    if node_ip == ip:
                        return node.name
            except ImportError:
                pass

        except (ValueError, AttributeError) as e:
            self._log_debug(f"Failed to parse address {raft_address}: {e}")

        return None

    # =========================================================================
    # PEER REPUTATION TRACKING
    # Jan 29, 2026: Moved from P2POrchestrator (Phase 5 Session 2)
    # Track peer reliability over time for better peer selection in P2P sync,
    # gossip, and other distributed operations.
    # =========================================================================

    def record_peer_interaction(
        self, peer_id: str, success: bool, interaction_type: str = "general"
    ) -> None:
        """Record a peer interaction for reputation tracking.

        Jan 29, 2026: Moved from P2POrchestrator._record_peer_interaction().

        PEER REPUTATION: Track success/failure rates for different interaction types:
        - sync: File sync operations
        - gossip: Gossip message exchanges
        - heartbeat: Heartbeat responses
        - command: Remote command executions
        """
        import time

        p2p = self._p2p
        if not hasattr(p2p, "_peer_reputation"):
            p2p._peer_reputation = {}

        if peer_id not in p2p._peer_reputation:
            p2p._peer_reputation[peer_id] = {
                "total_success": 0,
                "total_failure": 0,
                "recent_success": 0,
                "recent_failure": 0,
                "last_success": 0,
                "last_failure": 0,
                "last_reset": time.time(),
                "by_type": {},
            }

        rep = p2p._peer_reputation[peer_id]
        now = time.time()

        # Reset recent counters every hour
        if now - rep["last_reset"] > 3600:
            rep["recent_success"] = 0
            rep["recent_failure"] = 0
            rep["last_reset"] = now

        if success:
            rep["total_success"] += 1
            rep["recent_success"] += 1
            rep["last_success"] = now
        else:
            rep["total_failure"] += 1
            rep["recent_failure"] += 1
            rep["last_failure"] = now

        # Track by type
        if interaction_type not in rep["by_type"]:
            rep["by_type"][interaction_type] = {"success": 0, "failure": 0}
        if success:
            rep["by_type"][interaction_type]["success"] += 1
        else:
            rep["by_type"][interaction_type]["failure"] += 1

    def get_peer_reputation_score(self, peer_id: str) -> float:
        """Get reputation score for a peer (0-100, higher is better).

        Jan 29, 2026: Moved from P2POrchestrator._get_peer_reputation_score().

        PEER REPUTATION SCORE: Combines multiple factors:
        - Recent success rate (70% weight) - last hour
        - Historical success rate (20% weight) - all time
        - Recency bonus (10% weight) - recent activity
        """
        import time

        p2p = self._p2p
        if not hasattr(p2p, "_peer_reputation"):
            return 50.0  # Default neutral score

        rep = p2p._peer_reputation.get(peer_id)
        if not rep:
            return 50.0

        now = time.time()

        # Recent success rate (last hour)
        recent_total = rep["recent_success"] + rep["recent_failure"]
        recent_rate = rep["recent_success"] / max(1, recent_total)

        # Historical success rate
        total = rep["total_success"] + rep["total_failure"]
        historical_rate = rep["total_success"] / max(1, total)

        # Recency bonus (active peers get a boost)
        last_interaction = max(rep["last_success"], rep["last_failure"])
        recency_hours = (now - last_interaction) / 3600 if last_interaction > 0 else 24
        recency_score = max(0, 1.0 - (recency_hours / 24))  # Decays over 24 hours

        # Weighted score
        score = (recent_rate * 70) + (historical_rate * 20) + (recency_score * 10)

        return min(100.0, max(0.0, score))

    def get_peer_reputation_summary(self) -> dict:
        """Get summary of peer reputation for gossip propagation.

        Jan 29, 2026: Moved from P2POrchestrator._get_peer_reputation_summary().

        Share top/bottom peers by reputation to help cluster converge on
        reliable peer selection.
        """
        p2p = self._p2p
        if not hasattr(p2p, "_peer_reputation"):
            return {"reliable_peers": [], "unreliable_peers": []}

        scores = []
        for peer_id in p2p._peer_reputation:
            score = self.get_peer_reputation_score(peer_id)
            scores.append((peer_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)

        return {
            "reliable_peers": [{"peer": p, "score": round(s)} for p, s in scores[:5] if s >= 70],
            "unreliable_peers": [{"peer": p, "score": round(s)} for p, s in scores[-3:] if s < 30],
        }

    # ==========================================================================
    # RETIRED PEER PROBING (Jan 30, 2026)
    # ==========================================================================
    # Actively probe retired peers to detect recovery.
    # Retired nodes don't send heartbeats, so we must probe them periodically.
    # ==========================================================================

    async def probe_retired_peers_async(self) -> None:
        """Actively probe retired peers to detect recovery.

        Jan 30, 2026: Moved from P2POrchestrator._probe_retired_peers_async().

        Dec 30, 2025: Added to fix cluster connectivity after restart.
        Retired nodes don't send heartbeats, so we must probe them.
        This runs periodically (every PEER_RECOVERY_RETRY_INTERVAL) to
        detect nodes that have come back online after being retired.
        """
        p2p = self._p2p

        # Import NonBlockingAsyncLockWrapper (may not be available in all contexts)
        try:
            from scripts.p2p.non_blocking_lock import NonBlockingAsyncLockWrapper
        except ImportError:
            self._log_debug("NonBlockingAsyncLockWrapper not available, skipping probe")
            return

        # Collect retired peers (excluding self)
        # Mar 2026: Use lock-free snapshot instead of peers_lock for read-only collection
        retired = [
            p for p in p2p.get_peers_list_ro()
            if getattr(p, "retired", False) and p.node_id != p2p.node_id
        ]

        if not retired:
            return

        logger.debug(f"Probing {len(retired)} retired peers for recovery")

        # Use a short timeout for health checks
        timeout = aiohttp.ClientTimeout(total=5)

        for peer in retired:
            try:
                # Try to reach the peer's health endpoint
                url = f"http://{peer.host}:{peer.port}/health"
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(url) as resp:
                        if resp.status == 200:
                            # Node is alive - un-retire it
                            async with NonBlockingAsyncLockWrapper(p2p.peers_lock, "peers_lock", timeout=5.0):
                                if peer.node_id in p2p.peers:
                                    p2p.peers[peer.node_id].retired = False
                                    p2p.peers[peer.node_id].retired_at = 0.0
                                    p2p.peers[peer.node_id].last_heartbeat = time.time()

                            logger.info(f"Recovered retired peer via probe: {peer.node_id}")

                            # Jan 21, 2026: Track successful probe for diagnostics
                            if hasattr(p2p, "_probe_tracker") and p2p._probe_tracker:
                                try:
                                    p2p._probe_tracker.record_probe(
                                        node_id=peer.node_id,
                                        success=True,
                                        latency_ms=None,  # Could measure this
                                        transport="http",
                                    )
                                except Exception:
                                    pass

                            # Jan 21, 2026: Track state transition for diagnostics
                            if hasattr(p2p, "_peer_state_tracker") and p2p._peer_state_tracker:
                                try:
                                    from scripts.p2p.diagnostics import PeerState
                                    p2p._peer_state_tracker.record_transition(
                                        node_id=peer.node_id,
                                        to_state=PeerState.ALIVE,
                                        reason=None,
                                        details={"recovery_type": "probe_success"},
                                    )
                                except Exception:
                                    pass

                            # Emit HOST_ONLINE event
                            caps = []
                            if hasattr(peer, "gpu_type") and peer.gpu_type:
                                caps.append(f"gpu:{peer.gpu_type}")
                            await p2p._emit_host_online(peer.node_id, caps)

                            # Emit CLUSTER_CAPACITY_CHANGED
                            # Mar 2026: Use lock-free snapshot for read-only counting
                            _peers_snap = p2p.get_peers_list_ro()
                            alive_count = sum(
                                1 for p in _peers_snap
                                if p.is_alive() and not getattr(p, "retired", False)
                            )
                            gpu_count = sum(
                                1 for p in _peers_snap
                                if p.is_alive() and not getattr(p, "retired", False)
                                and getattr(p, "gpu_type", None)
                            )
                            training_count = sum(
                                1 for p in _peers_snap
                                if p.is_alive() and not getattr(p, "retired", False)
                                and getattr(p, "training_enabled", False)
                            )
                            safe_create_task(p2p._emit_cluster_capacity_changed(
                                total_nodes=len(_peers_snap),
                                alive_nodes=alive_count,
                                gpu_nodes=gpu_count,
                                training_nodes=training_count,
                                change_type="node_added",
                                change_details={"node_id": peer.node_id, "reason": "peer_recovered_via_probe"},
                            ), name=f"peer-network-capacity-changed-probe-{peer.node_id}")

            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
                # Still unreachable - remain retired
                logger.debug(f"Retired peer {peer.node_id} still unreachable: {e}")

                # Jan 21, 2026: Track failed probe for diagnostics
                if hasattr(p2p, "_probe_tracker") and p2p._probe_tracker:
                    try:
                        p2p._probe_tracker.record_probe(
                            node_id=peer.node_id,
                            success=False,
                            latency_ms=None,
                            transport="http",
                        )
                    except Exception:
                        pass

                # Jan 21, 2026: Track connection failure for diagnostics
                if hasattr(p2p, "_conn_failure_tracker") and p2p._conn_failure_tracker:
                    try:
                        p2p._conn_failure_tracker.record_failure(
                            node_id=peer.node_id,
                            error=e,
                            transport="http",
                            host=peer.host,
                            port=peer.port,
                        )
                    except Exception:
                        pass
                continue
            except Exception as e:
                # Unexpected error - log but don't crash
                logger.warning(f"Error probing retired peer {peer.node_id}: {e}")
                continue
