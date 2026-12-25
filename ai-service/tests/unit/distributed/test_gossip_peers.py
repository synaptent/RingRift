"""How gossip finds its peers, and what it does when one is down."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from app.config.cluster_config import load_cluster_config
from app.coordination.runners.sync_runners import create_gossip_sync
from app.distributed import gossip_sync
from app.distributed.gossip_sync import MAX_RETRY_DELAY, SYNC_INTERVAL, GossipSyncDaemon
from app.distributed.sync_coordinator import ClusterSyncStats, SyncCoordinator

HOSTS = {
    "hosts": {
        "worker-1": {"tailscale_ip": "100.64.0.1", "ssh_host": "203.0.113.1", "status": "ready"},
        "worker-2": {"ssh_host": "203.0.113.2", "gossip_port": 9771, "status": "ready"},
        "retired": {"ssh_host": "203.0.113.3", "status": "offline"},
        "full-disk": {"ssh_host": "203.0.113.4", "skip_sync_receive": True},
        "boss": {"ssh_host": "203.0.113.5", "role": "coordinator"},
    }
}
PEERS = {"worker-1": ("100.64.0.1", 8771), "worker-2": ("203.0.113.2", 9771)}


@pytest.fixture
def hosts_file(tmp_path, monkeypatch):
    """Both config readers use this host file."""
    path = tmp_path / "distributed_hosts.yaml"
    path.write_text(yaml.safe_dump(HOSTS))
    monkeypatch.setattr(gossip_sync, "default_peer_config_path", lambda: path)
    monkeypatch.setattr(
        "app.config.cluster_config.load_cluster_config",
        lambda config_path=None: load_cluster_config(path),
    )


def _addresses(daemon: GossipSyncDaemon) -> dict[str, tuple[str, int]]:
    return {name: (peer.host, peer.port) for name, peer in daemon.state.peers.items()}


@pytest.mark.asyncio
async def test_runner_gives_gossip_its_peers(hosts_file, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    started = []

    async def start(daemon):
        started.append(daemon)

    env = MagicMock(is_coordinator=False)
    with (
        patch("app.config.env.env", env),
        patch.object(socket, "socket"),  # The port probe
        patch.object(GossipSyncDaemon, "start", start),
    ):
        await create_gossip_sync()

    assert _addresses(started[0]) == PEERS


def _coordinator(tmp_path: Path) -> SyncCoordinator:
    provider = MagicMock(
        has_shared_storage=False, data_dir=tmp_path, selfplay_dir=tmp_path / "selfplay"
    )
    (tmp_path / "games").mkdir()
    # It opens or creates its manifest here.
    with patch("app.distributed.sync_coordinator.DEFAULT_DATA_DIR", tmp_path):
        return SyncCoordinator(provider=provider, config=MagicMock(enable_gossip=True, gossip_port=8999))


@pytest.mark.asyncio
async def test_coordinator_gives_gossip_its_peers(hosts_file, tmp_path):
    daemon = await _coordinator(tmp_path)._init_gossip()

    assert _addresses(daemon) == PEERS
    assert daemon.listen_port == 8999
    assert daemon.data_dir == tmp_path / "games"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("no token"), OSError("address in use")])
async def test_coordinator_still_syncs_when_gossip_cannot_start(hosts_file, tmp_path, error):
    coordinator = _coordinator(tmp_path)

    async def sync_once(*_):
        coordinator._running = False
        return ClusterSyncStats()

    with (
        patch.object(GossipSyncDaemon, "start", AsyncMock(side_effect=error)),
        patch.object(coordinator, "full_cluster_sync", side_effect=sync_once) as sync,
        patch.object(coordinator, "_check_data_server_health", AsyncMock()),  # Starts a server
    ):
        await asyncio.wait_for(coordinator.start_background_sync(interval_seconds=0), timeout=5)

    sync.assert_called_once()


@pytest.fixture
def clock(monkeypatch):
    now = MagicMock(return_value=1_000_000.0)
    monkeypatch.setattr(gossip_sync.time, "time", now)
    return now


@pytest.mark.asyncio
async def test_failed_peer_is_tried_again_and_recovers(tmp_path, clock):
    daemon = GossipSyncDaemon("me", tmp_path, {"peer": {"gossip_host": "203.0.113.1"}})
    peer = daemon.state.peers["peer"]
    daemon._sync_with_peer = AsyncMock(side_effect=ConnectionError("down"))

    await daemon._sync_cycle()
    assert not peer.is_healthy
    await daemon._sync_cycle()
    assert daemon._sync_with_peer.await_count == 1  # Not yet

    daemon._sync_with_peer.side_effect = None
    clock.return_value = peer.retry_at
    await daemon._sync_cycle()
    assert daemon._sync_with_peer.await_count == 2
    assert peer.is_healthy
    assert peer.failures == 0


@pytest.mark.asyncio
async def test_retries_slow_down_to_a_limit(tmp_path, clock):
    daemon = GossipSyncDaemon("me", tmp_path, {"peer": {"gossip_host": "203.0.113.1"}})
    peer = daemon.state.peers["peer"]
    daemon._sync_with_peer = AsyncMock(side_effect=ConnectionError("down"))

    delays = []
    for _ in range(12):
        await daemon._sync_cycle()
        delays.append(peer.retry_at - clock.return_value)
        clock.return_value = peer.retry_at

    assert delays[:3] == [2 * SYNC_INTERVAL, 4 * SYNC_INTERVAL, 8 * SYNC_INTERVAL]
    assert delays[-1] == MAX_RETRY_DELAY
