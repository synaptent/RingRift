"""The idle shutdown ends only computers that were measured as idle, and asks for waiting work."""

import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.coordination.providers.base import InstanceStatus
from app.coordination.unified_idle_shutdown_daemon import IdleShutdownConfig, UnifiedIdleShutdownDaemon


def answer(load):
    return SimpleNamespace(returncode=0, stdout=f"{load}, 1024, 24576\n")


NO_ANSWER = SimpleNamespace(returncode=-1, stdout="")


@pytest.fixture
def setup(monkeypatch):
    """One made-up computer, a made-up provider, and no network."""
    computer = MagicMock(id="c1", ip_address="10.0.0.1", ssh_port=22, ssh_user="u", cost_per_hour=2.0, tags={})
    computer.name, computer.status, computer.raw_data = "computer-1", InstanceStatus.RUNNING, {}
    provider = MagicMock()
    provider.name = "test"
    provider.list_instances = AsyncMock(return_value=[computer])
    provider.scale_down = AsyncMock(return_value={"c1": True})
    config = IdleShutdownConfig(min_nodes_to_retain=0, drain_period_seconds=0, idle_threshold_seconds=600)
    daemon = UnifiedIdleShutdownDaemon(provider=provider, config=config)

    ssh = AsyncMock(return_value=NO_ANSWER)
    monkeypatch.setattr("app.core.ssh.run_ssh_command_async", ssh)
    monkeypatch.setattr("app.coordination.unified_idle_shutdown_daemon.publish", AsyncMock())

    waiting = {"pending": 0}

    @asynccontextmanager
    async def backend():
        yield SimpleNamespace(get_work_status=AsyncMock(return_value={"by_status": waiting}))

    monkeypatch.setattr("app.coordination.p2p_backend.get_p2p_backend", AsyncMock(side_effect=backend))
    return SimpleNamespace(daemon=daemon, provider=provider, ssh=ssh, waiting=waiting)


async def an_hour_of_checks(setup):
    """The first check, an hour, and two more: one starts the drain period, one ends it."""
    await setup.daemon._check_and_terminate_idle_nodes()
    status = setup.daemon._node_status["c1"]
    if status.idle_since > 0:
        status.idle_since = time.time() - 3600
    await setup.daemon._check_and_terminate_idle_nodes()
    await setup.daemon._check_and_terminate_idle_nodes()


@pytest.mark.asyncio
async def test_a_computer_that_does_not_answer_is_kept(setup):
    await an_hour_of_checks(setup)
    setup.provider.scale_down.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_computer_measured_as_idle_is_ended(setup):
    setup.ssh.return_value = answer(0)
    await an_hour_of_checks(setup)
    setup.provider.scale_down.assert_awaited_once_with(["c1"])


@pytest.mark.asyncio
async def test_an_idle_computer_is_kept_while_work_is_waiting(setup):
    setup.ssh.return_value = answer(0)
    setup.waiting["pending"] = 20
    await an_hour_of_checks(setup)
    setup.provider.scale_down.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_answer_during_the_drain_period_starts_over(setup):
    setup.ssh.return_value = answer(0)
    await setup.daemon._check_and_terminate_idle_nodes()
    setup.daemon._node_status["c1"].idle_since = time.time() - 3600
    await setup.daemon._check_and_terminate_idle_nodes()
    assert "c1" in setup.daemon._draining_nodes

    setup.ssh.return_value = NO_ANSWER
    await setup.daemon._check_and_terminate_idle_nodes()

    assert "c1" not in setup.daemon._draining_nodes
    setup.provider.scale_down.assert_not_awaited()
