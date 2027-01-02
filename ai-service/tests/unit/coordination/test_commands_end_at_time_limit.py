"""Commands of the coordination modules end when they run into their time limit.

Without that, an ssh or rsync without an answer keeps running after its caller
has given up, and every new try adds another one.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.coordination import config_sync_daemon, distribution_delivery_mixin
from app.coordination.distribution_shared import DataType
from app.coordination.node_availability.providers.tailscale_checker import TailscaleChecker
from app.coordination.p2p_auto_deployer import P2PAutoDeployer, P2PDeploymentConfig
from app.coordination.rsync_command_builder import RsyncCommand
from app.coordination.ssh_recovery_utils import SSHConfig, SSHRecoveryHelper
from app.coordination.unified_distribution_daemon import UnifiedDistributionDaemon
from app.coordination.unified_inventory import UnifiedInventory

HOST = "time-limit-test.invalid"
NODE = {"ssh_host": HOST, "ssh_user": "nobody"}


async def _rsync_command():
    await RsyncCommand(args=["rsync", "a", "b"], timeout=30).execute_async()


def _distribution(monkeypatch):
    daemon = UnifiedDistributionDaemon()

    async def remote_path(_target):
        return HOST, "nobody", "/data", None

    monkeypatch.setattr(daemon, "_get_remote_path", remote_path)
    return daemon


def _config_sync(monkeypatch, tmp_path):
    hosts = SimpleNamespace(hosts_raw={"node": NODE})
    monkeypatch.setattr(config_sync_daemon, "load_cluster_config", lambda *_args, **_kwargs: hosts)
    return config_sync_daemon.ConfigSyncDaemon(config_path=str(tmp_path / "hosts.yaml"))


def _tailscale(monkeypatch):
    checker = TailscaleChecker()
    checker._tailscale_path = "tailscale"
    checker.enable()
    return checker


CALLS = {
    "distribution: copy": lambda mp, tmp: _distribution(mp)._distribute_via_rsync(
        Path("a.npz"), {"host": HOST}, DataType.NPZ
    ),
    "distribution: find path": lambda mp, tmp: _distribution(mp)._discover_remote_path(HOST),
    "distribution: checksum": lambda mp, tmp: _distribution(mp)._verify_remote_checksum(
        {"host": HOST}, Path("a.npz"), "abc", DataType.NPZ
    ),
    "config: pull": lambda mp, tmp: _config_sync(mp, tmp)._pull_config("node"),
    "config: push": lambda mp, tmp: _config_sync(mp, tmp)._push_config_to_node("node"),
    "rsync command": lambda mp, tmp: _rsync_command(),
    "inventory: vast": lambda mp, tmp: UnifiedInventory()._discover_vast(),
    "inventory: tailscale": lambda mp, tmp: UnifiedInventory()._discover_tailscale(),
    "inventory: hetzner": lambda mp, tmp: UnifiedInventory()._discover_hetzner(),
    "ssh recovery: command": lambda mp, tmp: SSHRecoveryHelper()._execute_once(SSHConfig(host=HOST), "true", 30),
    "ssh recovery: close master": lambda mp, tmp: SSHRecoveryHelper().invalidate_control_master(HOST),
    "deployer: health": lambda mp, tmp: P2PAutoDeployer(P2PDeploymentConfig()).check_p2p_health("node", NODE),
    "deployer: deploy": lambda mp, tmp: P2PAutoDeployer(P2PDeploymentConfig()).deploy_p2p_to_node("node", NODE),
    "deployer: mesh": lambda mp, tmp: P2PAutoDeployer(P2PDeploymentConfig())._verify_mesh_join(
        "node", NODE, max_retries=1, retry_delay=0
    ),
    "tailscale: available": lambda mp, tmp: _tailscale(mp).check_api_availability(),
    "tailscale: instances": lambda mp, tmp: _tailscale(mp).get_instance_states(),
}


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("name", CALLS)
async def test_command_without_an_answer_is_ended(monkeypatch, tmp_path, name) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))  # closing an ssh master removes files in ~/.ssh
    monkeypatch.setattr(distribution_delivery_mixin, "_remote_path_cache", {})
    started: list[asyncio.subprocess.Process] = []
    real_exec = asyncio.create_subprocess_exec
    real_wait_for = asyncio.wait_for

    async def no_answer(*_command, **options):
        started.append(await real_exec("sleep", "60", **options))
        return started[-1]

    async def no_answer_shell(_command, **options):
        # Ending only the shell would leave rsync running.
        assert options.get("start_new_session") is True
        return await no_answer(**options)

    async def short_limit(awaitable, timeout):
        return await real_wait_for(awaitable, 0.05 if timeout >= 5 else timeout)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_answer)
    monkeypatch.setattr(asyncio, "create_subprocess_shell", no_answer_shell)
    monkeypatch.setattr(asyncio, "wait_for", short_limit)
    try:
        with suppress(asyncio.TimeoutError):
            await CALLS[name](monkeypatch, tmp_path)
        assert started
        deadline = time.monotonic() + 5
        while any(_is_running(proc.pid) for proc in started) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert [proc.pid for proc in started if _is_running(proc.pid)] == []
    finally:
        for proc in started:
            with suppress(ProcessLookupError):
                os.kill(proc.pid, signal.SIGKILL)
            await proc.wait()
