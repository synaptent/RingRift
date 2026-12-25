"""No program ends or stops a rented computer unless RINGRIFT_PROVIDER_ACTIONS_ENABLED is on.

The provider and its command line are stand-ins: nothing here contacts a cloud provider.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import unified_scheduler
from app.coordination.unified_idle_shutdown_daemon import (
    IdleShutdownConfig,
    NodeIdleStatus,
    UnifiedIdleShutdownDaemon,
)

SETTING = "RINGRIFT_PROVIDER_ACTIONS_ENABLED"
OFF = [None, "", "0", "false"]
ON = ["1", "true"]


def _set(monkeypatch, value):
    monkeypatch.delenv(SETTING, raising=False)
    if value is not None:
        monkeypatch.setenv(SETTING, value)


def _idle_daemon(**changes) -> UnifiedIdleShutdownDaemon:
    provider = MagicMock()
    provider.name = "test"
    provider.is_configured.return_value = True
    provider.list_instances = AsyncMock(return_value=[])
    provider.scale_down = AsyncMock(return_value={"rented-1": True})
    return UnifiedIdleShutdownDaemon(provider, IdleShutdownConfig(drain_period_seconds=0, **changes))


async def _start_and_check(daemon: UnifiedIdleShutdownDaemon) -> int:
    """How often the provider was asked for its computers. The loop itself isn't started."""
    daemon._running = True
    with patch.multiple(
        "app.coordination.unified_idle_shutdown_daemon",
        HAS_PROTOCOLS=False,
    ):
        await daemon._on_start()
    await daemon._run_cycle()
    return daemon._provider.list_instances.await_count


@pytest.mark.asyncio
@pytest.mark.parametrize("value", OFF)
async def test_the_idle_shutdown_is_off_by_default(monkeypatch, caplog, value):
    _set(monkeypatch, value)
    daemon = _idle_daemon()
    with caplog.at_level(logging.INFO):
        assert await _start_and_check(daemon) == 0
    assert not daemon._running
    assert f"{SETTING}=true" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ON)
async def test_the_idle_shutdown_can_be_switched_on(monkeypatch, value):
    _set(monkeypatch, value)
    daemon = _idle_daemon()
    assert await _start_and_check(daemon) == 1
    assert daemon._running

    node = NodeIdleStatus(
        instance_id="rented-1", instance_name="rented-1", provider="test", ip_address="", idle_since=time.time() - 9999
    )
    assert not await daemon._terminate_node(node)  # The drain period starts
    assert await daemon._terminate_node(node)
    daemon._provider.scale_down.assert_awaited_once_with(["rented-1"])


@pytest.mark.asyncio
async def test_a_dry_run_needs_no_switch(monkeypatch):
    _set(monkeypatch, None)
    daemon = _idle_daemon(dry_run=True)
    assert await _start_and_check(daemon) == 1
    assert await daemon._terminate_node(
        NodeIdleStatus(instance_id="rented-1", instance_name="rented-1", provider="test", ip_address="")
    )
    daemon._provider.scale_down.assert_not_awaited()


async def _cancel_a_job(*exit_codes: int) -> tuple[bool, list[str]]:
    """The answer, and which vastai commands were given. Each ends with the next exit code."""
    given = []

    async def vastai(_program, command, *_rest, **_options):
        given.append(command)
        return SimpleNamespace(communicate=AsyncMock(return_value=(b"", b"")), returncode=exit_codes[len(given) - 1])

    scheduler = MagicMock()
    scheduler._parse_vast_instance_id.return_value = "123"
    with patch.object(unified_scheduler.asyncio, "create_subprocess_exec", vastai):
        answer = await unified_scheduler.UnifiedScheduler._cancel_vast_job(scheduler, "vast-123-1")
    return answer, given


@pytest.mark.asyncio
@pytest.mark.parametrize("value", OFF)
async def test_the_scheduler_does_not_stop_the_computer_by_default(monkeypatch, caplog, value):
    _set(monkeypatch, value)
    assert await _cancel_a_job(1) == (False, ["execute"])
    assert f"{SETTING}=true" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ON)
async def test_the_scheduler_can_be_allowed_to_stop_it(monkeypatch, value):
    _set(monkeypatch, value)
    assert await _cancel_a_job(1, 0) == (True, ["execute", "stop"])


@pytest.mark.asyncio
async def test_ending_only_the_job_needs_no_switch(monkeypatch):
    _set(monkeypatch, None)
    assert await _cancel_a_job(0) == (True, ["execute"])
