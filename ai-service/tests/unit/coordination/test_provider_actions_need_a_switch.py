"""No program rents, restarts or replaces a rented computer unless somebody switched that on.

Every provider is a stand-in: nothing here contacts a cloud provider.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import recovery_orchestrator as orchestrator_module
from app.coordination.availability.provisioner import ClusterCapacity, Provisioner
from app.coordination.availability.recovery_engine import RecoveryEngine, RecoveryEngineConfig, RecoveryResult
from app.coordination.node_recovery_daemon import NodeRecoveryConfig, NodeRecoveryDaemon
from app.providers import Provider
from scripts import vast_autoscaler

PROVIDER_SETTING = "RINGRIFT_PROVIDER_ACTIONS_ENABLED"
NODE_SETTING = "RINGRIFT_NODE_RECOVERY_ENABLED"
OFF = [None, "", "0", "false"]
ON = ["1", "true"]


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    monkeypatch.delenv(PROVIDER_SETTING, raising=False)
    monkeypatch.delenv(NODE_SETTING, raising=False)


def _set(monkeypatch, name, value):
    if value is not None:
        monkeypatch.setenv(name, value)


async def _node_recovery_cycle() -> AsyncMock:
    daemon = NodeRecoveryDaemon(NodeRecoveryConfig.from_env())
    with patch.object(daemon, "_check_nodes", new=AsyncMock()) as check:
        await daemon._run_cycle()
    return check


@pytest.mark.asyncio
@pytest.mark.parametrize("value", OFF)
async def test_node_recovery_is_off_by_default_and_obeys_its_switch(monkeypatch, caplog, value):
    """The switch used to be read, but the daemon went on regardless."""
    _set(monkeypatch, NODE_SETTING, value)
    with caplog.at_level(logging.INFO):
        check = await _node_recovery_cycle()
    check.assert_not_awaited()
    assert f"{NODE_SETTING}=true" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ON)
async def test_node_recovery_can_be_switched_on(monkeypatch, value):
    _set(monkeypatch, NODE_SETTING, value)
    (await _node_recovery_cycle()).assert_awaited_once()


async def _provisioner_cycle() -> AsyncMock:
    provisioner = Provisioner()
    provisioner._pending_provisions = 2
    refused = SimpleNamespace(success=False)
    with (
        patch.object(provisioner, "_get_cluster_capacity", new=AsyncMock(return_value=ClusterCapacity())),
        patch.object(provisioner, "_check_budget", new=AsyncMock(return_value=True)),
        patch.object(provisioner, "_emit_provision_failed", new=AsyncMock()),
        patch.object(provisioner, "_provision_nodes", new=AsyncMock(return_value=refused)) as rent,
    ):
        await provisioner._run_cycle()
    return rent


@pytest.mark.asyncio
@pytest.mark.parametrize("value", OFF)
async def test_the_provisioner_rents_nothing_by_default(monkeypatch, caplog, value):
    _set(monkeypatch, PROVIDER_SETTING, value)
    with caplog.at_level(logging.INFO):
        rent = await _provisioner_cycle()
    rent.assert_not_awaited()
    assert f"{PROVIDER_SETTING}=true" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ON)
async def test_the_provisioner_can_be_switched_on(monkeypatch, value):
    _set(monkeypatch, PROVIDER_SETTING, value)
    (await _provisioner_cycle()).assert_awaited_once()


async def _steps_of_the_recovery_engine() -> list[str]:
    """Every step fails, so the engine goes through all it may take."""
    engine = RecoveryEngine(RecoveryEngineConfig(max_attempts_per_action=1, backoff_base_seconds=0))
    steps = []

    async def fail(node, action):
        steps.append(action.name)
        return RecoveryResult(node_id=node.name, action=action, success=False, duration_seconds=0.0)

    with (
        patch.object(engine, "_get_node", new=AsyncMock(return_value=SimpleNamespace(name="rented-1"))),
        patch.object(engine, "_execute_recovery", new=fail),
        patch.object(engine, "_emit_recovery_failed", new=AsyncMock()),
        patch.object(engine, "_emit_node_failed_permanently", new=AsyncMock()) as gave_up,
    ):
        await engine._attempt_recovery("rented-1", None)
    gave_up.assert_awaited_once()
    return steps


@pytest.mark.asyncio
async def test_the_recovery_engine_leaves_the_rented_computer_alone(caplog):
    with caplog.at_level(logging.INFO):
        steps = await _steps_of_the_recovery_engine()
    assert steps == ["RESTART_P2P", "RESTART_TAILSCALE"]
    assert f"{PROVIDER_SETTING}=true" in caplog.text


@pytest.mark.asyncio
async def test_the_recovery_engine_can_be_switched_on(monkeypatch):
    monkeypatch.setenv(PROVIDER_SETTING, "true")
    assert await _steps_of_the_recovery_engine() == [
        "RESTART_P2P",
        "RESTART_TAILSCALE",
        "REBOOT_INSTANCE",
        "RECREATE_INSTANCE",
    ]


def _steps_of_the_orchestrator() -> list[str]:
    managers = ("LambdaManager", "VastManager", "HetznerManager", "AWSManager", "TailscaleManager")
    with patch.multiple(orchestrator_module, **{name: MagicMock() for name in managers}):
        orchestrator = orchestrator_module.RecoveryOrchestrator(
            health_orchestrator=MagicMock(), alerts_config_path="no-such-file.yaml"
        )
    state = orchestrator_module.NodeRecoveryState(node_id="rented-1")
    steps = []
    while action := orchestrator._get_next_action(state, SimpleNamespace(provider=Provider.VAST)):
        state.action_cooldowns[action] = time.time()
        steps.append(action.name)
    return steps


def test_the_orchestrator_calls_a_person_instead_of_the_provider(caplog):
    with caplog.at_level(logging.INFO):
        steps = _steps_of_the_orchestrator()
    assert steps == ["RESTART_P2P", "RESTART_TAILSCALE", "ALERT_HUMAN"]
    assert f"{PROVIDER_SETTING}=true" in caplog.text


def test_the_orchestrator_can_be_switched_on(monkeypatch):
    monkeypatch.setenv(PROVIDER_SETTING, "true")
    assert _steps_of_the_orchestrator() == [
        "RESTART_P2P",
        "RESTART_TAILSCALE",
        "SOFT_REBOOT",
        "HARD_REBOOT",
        "REPROVISION",
        "ALERT_HUMAN",
    ]


@pytest.mark.parametrize("value, runs", [(None, False), ("false", False), ("true", True)])
def test_the_autoscalers_cron_mode_asks_the_switch(monkeypatch, value, runs):
    _set(monkeypatch, PROVIDER_SETTING, value)
    with patch.object(vast_autoscaler, "cmd_scale") as scale:
        vast_autoscaler.cmd_auto(vast_autoscaler.ScalingConfig())
    assert scale.called is runs
