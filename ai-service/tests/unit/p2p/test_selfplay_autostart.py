"""Nothing starts self-play by itself unless RINGRIFT_SELFPLAY_AUTOSTART is on.

Stand-ins only: no process, daemon or network is started, and no game is played.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import selfplay_autostart
from app.coordination.cluster_watchdog_daemon import ClusterWatchdogDaemon, WatchdogNodeStatus
from app.coordination.idle_resource_spawn_mixin import IdleResourceSpawnMixin
from app.coordination.types import BoardType
from app.coordination.utilization_optimizer import UtilizationOptimizer
from app.coordination.work_queue import WorkItem, WorkQueue, WorkType
from app.integration.p2p_integration import P2PIntegrationConfig, P2PSelfplayBridge
from scripts import vast_keepalive as keepalive
from scripts.master_loop import MasterLoopController
from scripts.node_resilience import NodeResilience
from scripts.p2p.loop_registry import _register_worker_pull
from scripts.p2p.loops.autonomous_queue_loop import AutonomousQueuePopulationLoop
from scripts.p2p.loops.job_loops import IdleDetectionConfig, IdleDetectionLoop
from scripts.p2p.managers.job_coordination_manager import JobCoordinationManager
from scripts.p2p.mixins.autonomous_work_mixin import AutonomousWorkMixin
from scripts.p2p.mixins.job_management_mixin import JobManagementMixin
from scripts.p2p.orchestrators.process_spawner_orchestrator import ProcessSpawnerOrchestrator
from scripts.p2p.work_executors.selfplay_executor import execute_selfplay_work

GAME = {"board_type": "hex8", "num_players": 2, "engine_mode": "gumbel-mcts"}


AI_SERVICE = Path(__file__).resolve().parents[3]


def _node(**changes):
    values = {
        "node_id": "worker", "has_gpu": True, "gpu_name": "H100", "gpu_percent": 5.0, "disk_percent": 0.0,
        "memory_percent": 0.0, "memory_gb": 64, "selfplay_jobs": 0, "training_jobs": 0,
        "is_alive": lambda: True, "is_healthy": lambda: True, "get_load_score": lambda: 0.0,
    }
    return SimpleNamespace(**(values | changes))


async def leader_distribution():
    p2p = MagicMock(
        node_id="leader", self_info=None, gpu_idle_since={}, job_orchestration=None, improvement_cycle_manager=None,
        _request_remote_job=AsyncMock(),
    )
    p2p._get_peers_snapshot_nonblocking.return_value = [_node()]
    p2p._get_node_job_preference.return_value = "both"
    p2p.selfplay_scheduler.get_target_jobs_for_node.return_value = 1
    p2p.selfplay_scheduler.get_hybrid_job_targets.return_value = {"gpu_jobs": 1, "cpu_only_jobs": 0, "total_jobs": 1}
    with patch(
        "scripts.p2p.managers.work_discovery_manager._is_selfplay_enabled_for_node_id", return_value=True
    ):
        await ProcessSpawnerOrchestrator(p2p).manage_cluster_jobs()
    return p2p._request_remote_job.call_count


async def leader_gpu_scaling():
    leader = MagicMock(_last_gpu_auto_scale=0, _gpu_idle_since_worker=1)
    leader._get_peers_snapshot_nonblocking.return_value = [_node()]
    start = leader.job_coordination_manager.schedule_diverse_selfplay_on_node = AsyncMock(return_value={})
    with patch("app.coordination.node_policies.get_policy_manager", return_value=None):
        await JobManagementMixin._auto_scale_gpu_utilization(leader)
    return start.call_count


async def local_gpu_scaling():
    manager = JobCoordinationManager(orchestrator=MagicMock(node_id="worker", self_info=_node()))
    manager._local_gpu_idle_since = 1
    with (
        patch.object(manager, "_local_selfplay_allowed", return_value=True),
        patch.object(manager, "_pick_weighted_config", return_value=GAME),
        patch.object(manager, "_emit_batch_scheduled", AsyncMock()),
        patch.object(manager, "_emit_batch_dispatched", AsyncMock()),
        patch.object(manager, "_start_local_job", AsyncMock()) as start,
    ):
        await manager.local_gpu_auto_scale()
    return start.call_count


async def predictive_scaling():
    leader = MagicMock()
    leader.selfplay_scheduler.get_job_for_node = AsyncMock(return_value=GAME)
    start = leader.job_manager.dispatch_selfplay_job = AsyncMock(return_value={"success": True})
    await AutonomousWorkMixin._spawn_preemptive_selfplay_job(leader, {"node_id": "worker"})
    return start.call_count


async def idle_node_detection():
    start = AsyncMock()
    loop = IdleDetectionLoop(
        get_role=lambda: "leader",
        get_peers=lambda: {"worker": {"has_gpu": True, "gpu_percent": 5.0, "selfplay_jobs": 0}},
        on_idle_detected=start,
        config=IdleDetectionConfig(idle_duration_threshold_seconds=1, min_nodes_to_keep=0),
    )
    loop._idle_since["worker"] = 1
    await loop._run_once()
    assert loop._detected_count == start.call_count
    return start.call_count


async def autonomous_queue():
    loop = AutonomousQueuePopulationLoop(MagicMock())
    with patch.object(loop, "_create_work_item", return_value={"work_type": "selfplay"}):
        await loop._populate_local_queue()
    return len(loop._local_queue)


async def queued_job():
    manager = SimpleNamespace(run_gpu_selfplay_job=AsyncMock(return_value=True))
    work = {"work_id": "w"}
    with patch("scripts.p2p.managers.work_discovery_manager._is_selfplay_enabled_for_node", return_value=True):
        started = await execute_selfplay_work(work, GAME, manager, MagicMock())
    assert started is ("error" not in work)
    return manager.run_gpu_selfplay_job.call_count


async def idle_resource_daemon():
    daemon = MagicMock()
    for name in (
        "_broadcast_local_state", "_update_scheduler_priorities", "_refresh_backpressure_signal",
        "_enforce_process_limits", "_emit_idle_resource_events", "_spawn_selfplay",
    ):
        setattr(daemon, name, AsyncMock(return_value=True))
    daemon._get_cluster_nodes = AsyncMock(return_value=[_node()])
    daemon._get_queue_depth = AsyncMock(return_value=0)
    daemon._get_dynamic_max_spawns.return_value = 1
    await IdleResourceSpawnMixin._check_and_spawn(daemon)
    return daemon._spawn_selfplay.call_count


async def cluster_watchdog():
    daemon = ClusterWatchdogDaemon()
    node = WatchdogNodeStatus(node_id="worker", provider="vast", ssh_cmd="none", gpu_utilization=0.0, is_reachable=True)
    with (
        patch.object(daemon, "_discover_nodes", AsyncMock(return_value=[node])),
        patch.object(daemon, "_check_node_status", AsyncMock()),
        patch.object(daemon, "_activate_node", AsyncMock(return_value=True)) as start,
    ):
        await daemon._run_cycle()
    assert node.consecutive_failures == 0
    return start.call_count


async def utilization_optimizer():
    optimizer = MagicMock(health_orchestrator=MagicMock(node_health={}))
    optimizer.get_underutilized_nodes = AsyncMock(return_value=[("worker", MagicMock())])
    optimizer._select_board_for_node.return_value = BoardType.HEX8
    optimizer.spawn_selfplay_job = AsyncMock(return_value=SimpleNamespace(action="spawn_selfplay", success=True))
    await UtilizationOptimizer.optimize_cluster(optimizer)
    return optimizer.spawn_selfplay_job.call_count


async def p2p_integration():
    client = MagicMock(start_selfplay=AsyncMock(return_value={}))
    client.get_cluster_status = AsyncMock(return_value={"selfplay_rate": 0})
    client.get_nodes = AsyncMock(return_value=[_node(is_healthy=True)])
    await P2PSelfplayBridge(client, P2PIntegrationConfig()).auto_scale()
    return client.start_selfplay.call_count


async def master_loop():
    queue = MagicMock(add_work_async=AsyncMock())
    with (
        patch("app.config.cluster_config.load_cluster_config", return_value=SimpleNamespace(hosts_raw={})),
        patch("app.coordination.selfplay_engine_bandit.get_selfplay_engine_bandit") as bandit,
        patch("app.coordination.work_queue.get_work_queue", return_value=queue),
    ):
        bandit.return_value.select_engine.return_value = "gumbel-mcts"
        await MasterLoopController._dispatch_selfplay_to_node(MagicMock(_states={}), "worker", "hex8", 2, 10)
    return queue.add_work_async.call_count


async def node_resilience():
    service = MagicMock()
    service._start_fallback_jobs_via_orchestrator.return_value = False
    NodeResilience.start_local_fallback_work(service)
    assert service._start_fallback_jobs_via_orchestrator.call_count == service._start_fallback_processes_direct.call_count
    return service._start_fallback_processes_direct.call_count


async def vast_keepalive():
    computer = {"id": "1", "status": "running", "reachable": True, "selfplay_running": False}
    names = ("run_keepalive_cycle", "run_restart_stopped", "sync_code_on_instance")
    with (
        patch.multiple(keepalive, **dict.fromkeys(names, MagicMock())),
        patch.object(keepalive, "run_status_check", return_value=[computer]),
        patch.object(keepalive, "get_all_instances", return_value=[{"id": "1"}]),
        patch.object(keepalive, "restart_workers_on_instance") as start,
        patch.object(keepalive.subprocess, "run"),
    ):
        keepalive.run_auto_cycle()
    return start.call_count


ROUTES = [
    leader_distribution, leader_gpu_scaling, local_gpu_scaling, predictive_scaling, idle_node_detection,
    autonomous_queue, queued_job, idle_resource_daemon, cluster_watchdog, utilization_optimizer,
    p2p_integration, master_loop, node_resilience, vast_keepalive,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_a_route_starts_self_play_only_if_the_setting_is_on(route, monkeypatch):
    monkeypatch.delenv("RINGRIFT_SELFPLAY_AUTOSTART", raising=False)
    assert await route() == 0
    monkeypatch.setenv("RINGRIFT_SELFPLAY_AUTOSTART", "false")
    assert await route() == 0
    monkeypatch.setenv("RINGRIFT_SELFPLAY_AUTOSTART", "true")
    assert await route() > 0


def test_the_log_names_a_waiting_route_once(monkeypatch, caplog):
    monkeypatch.delenv("RINGRIFT_SELFPLAY_AUTOSTART", raising=False)
    monkeypatch.setattr(selfplay_autostart, "_reported", set())
    with caplog.at_level("INFO"):
        for route in ("One", "One", "Two"):
            assert not selfplay_autostart.may_autostart_selfplay(route)
    assert [record.getMessage().split()[0] for record in caplog.records] == ["One", "Two"]


@pytest.mark.parametrize("setting, claimed", [(None, False), ("true", True)])
def test_queued_self_play_stays_in_the_queue_while_the_setting_is_off(monkeypatch, setting, claimed):
    """The worker doesn't claim it."""
    monkeypatch.delenv("RINGRIFT_SELFPLAY_AUTOSTART", raising=False)
    if setting:
        monkeypatch.setenv("RINGRIFT_SELFPLAY_AUTOSTART", setting)
    source = "scripts.p2p.managers.work_discovery_manager."
    with (
        patch("scripts.p2p.loops.WorkerPullLoop") as loop,
        patch(source + "_is_selfplay_enabled_for_node", return_value=True),
        patch(source + "_is_training_enabled_for_node", return_value=True),
    ):
        assert _register_worker_pull(MagicMock(), MagicMock(), MagicMock(), []) == 1
        types = loop.call_args.kwargs["get_allowed_work_types"]()
    assert ("selfplay" in types) is claimed
    assert "tournament" in types


@pytest.mark.parametrize("batch", [False, True])
def test_an_old_job_is_never_handed_out(tmp_path, caplog, batch):
    """After a long stop a node may ask for work before the first clean-up."""
    queue = WorkQueue(db_path=tmp_path / "queue.db", use_raft=False)
    queue.policy_manager = None
    hour = 3600
    for name, age, work_type in (
        *((f"old {old_type.value}", 90 * 24 * hour, old_type) for old_type in WorkType),
        ("new", hour, WorkType.SELFPLAY),
        ("other", hour, WorkType.TOURNAMENT),
    ):
        config = {"board_type": "hex8", "num_players": 2, "engine_mode": "heuristic"}
        queue.add_work(
            WorkItem(work_id=name, work_type=work_type, config=config, created_at=time.time() - age), force=True
        )

    if batch:
        claimed = queue.claim_work_batch("node", 10)
    else:
        claimed = [item for _ in range(3) if (item := queue.claim_work("node"))]
    assert sorted(item.work_id for item in claimed) == ["new", "other"]

    with caplog.at_level("WARNING"):
        assert queue.cleanup_stale_items()["removed_stale_pending"] == len(WorkType)
    assert set(queue.items) == {"new", "other"}
    assert "old training (training)" in caplog.text


@pytest.mark.parametrize("end", ["fails", "is released", "times out"])
@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("cleanup", [None, "cleanup_stale_items", "_inline_cleanup"])
def test_a_long_job_still_gets_its_next_try(tmp_path, end, stopped, cleanup):
    """It waits since its last try ended, which a timeout may have done long ago."""
    queue = WorkQueue(db_path=tmp_path / "queue.db", use_raft=False)
    queue.policy_manager = None
    queue.add_work(WorkItem(work_id="long", work_type=WorkType.TRAINING, timeout_seconds=5 * 3600), force=True)
    item = queue.claim_work("node")
    away = 24 * 3600 if stopped else 0
    item.created_at -= 6 * 3600 + away
    item.claimed_at -= 5.1 * 3600 + away

    if end == "fails":
        queue.fail_work("long", "error")
    elif end == "is released":
        queue.release_work("long")
    else:
        assert queue.check_timeouts() == ["long"]
    # A worker that reports the end does so now
    expired = stopped and end == "times out"
    if cleanup:
        getattr(queue, cleanup)()
        assert ("long" in queue.items) is not expired
    assert (queue.claim_work("node") is None) is expired
    if cleanup and not expired:
        getattr(queue, cleanup)()
        assert "long" in queue.items  # The new try has only begun


@pytest.mark.parametrize("setting, restarted", [(None, 0), ("false", 0), ("true", 1)])
def test_stopped_rented_computers_need_a_setting_of_their_own(monkeypatch, setting, restarted):
    monkeypatch.setenv("RINGRIFT_SELFPLAY_AUTOSTART", "true")  # Isn't enough
    monkeypatch.delenv("RINGRIFT_VAST_RESTART_STOPPED", raising=False)
    if setting:
        monkeypatch.setenv("RINGRIFT_VAST_RESTART_STOPPED", setting)
    with (
        patch.object(keepalive, "run_keepalive_cycle"),
        patch.object(keepalive, "run_status_check", return_value=[]),
        patch.object(keepalive, "get_all_instances", return_value=[{"id": 77, "actual_status": "stopped"}]),
        patch.object(keepalive, "start_instance", return_value=True) as start,
        patch.object(keepalive.subprocess, "run"),
        patch.object(keepalive.logger, "warning") as warning,
    ):
        keepalive.run_auto_cycle()
    assert start.call_count == restarted
    assert warning.call_count == 1 - restarted
    if warning.called:
        assert "(77)" in warning.call_args.args[0]


def test_boot_files_ask_the_setting():
    """The files are only read, except for the line of the AWS script that asks."""
    for name in ("ringrift-selfplay@", "ringrift-selfplay-worker", "ringrift-training"):
        lines = (AI_SERVICE / f"config/systemd/{name}.service").read_text().splitlines()
        assert 'ExecCondition=/usr/bin/test "${RINGRIFT_SELFPLAY_AUTOSTART}" = true' in lines
        assert {"EnvironmentFile=/etc/ringrift/node.conf", "EnvironmentFile=-/etc/ringrift/node.conf"} & set(lines)

    script = (AI_SERVICE / "cloud/aws/user-data.sh").read_text().splitlines()
    [guard] = [line for line in script if "RINGRIFT_SELFPLAY_AUTOSTART" in line]
    assert script.index(guard) < next(i for i, line in enumerate(script) if "curl" in line)
    for setting, goes_on in ((None, False), ("false", False), ("true", True)):
        env = {} if setting is None else {"RINGRIFT_SELFPLAY_AUTOSTART": setting}
        run = subprocess.run(["/bin/bash", "-c", guard + "\necho plays"], env=env, capture_output=True, text=True)
        assert run.returncode == 0
        assert ("plays" in run.stdout.splitlines()) is goes_on
