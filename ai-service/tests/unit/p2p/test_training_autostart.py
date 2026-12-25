"""No training, evaluation or tournament starts by itself unless RINGRIFT_TRAINING_AUTOSTART is on.

Stand-ins only: no process, daemon or network is started, and no game is played.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import training_autostart
from app.coordination import integration_bridge
from app.coordination.daemon_event_handlers import DaemonEventHandlers
from app.coordination.daemon_types import DaemonState, DaemonType
from app.coordination.feedback import evaluation_feedback_mixin
from app.coordination.feedback.evaluation_feedback_mixin import EvaluationFeedbackMixin
from app.coordination.pipeline_trigger_mixin import PipelineTriggerMixin
from app.coordination.types import BackpressureLevel
from app.coordination.unified_queue_populator import QueuePopulatorConfig, UnifiedQueuePopulator
from app.integration.model_lifecycle import TrainingTrigger
from app.integration.p2p_integration import integrate_lifecycle_with_p2p
from app.training import train_cli
from scripts import (
    periodic_harvest,
    resource_aware_router,
    run_training_loop,
    smart_work_router,
    training_completion_watcher,
    unified_promotion_daemon,
)
from scripts.master_loop import MasterLoopController
from scripts.p2p.handlers.training_control import NodeRole, TrainingControlHandlersMixin
from scripts.p2p.loops.comprehensive_evaluation_loop import ComprehensiveEvaluationLoop
from scripts.p2p.loops.data_loops import DataManagementLoop
from scripts.p2p.loops.validation_loop import ValidationLoop
from scripts.p2p.managers import cmaes_coordinator, tournament_manager
from scripts.p2p.mixins import training_pipeline_mixin
from scripts.p2p.mixins.training_pipeline_mixin import TrainingPipelineMixin
from scripts.p2p.training_file import TrainingFileKind

SETTING = "RINGRIFT_TRAINING_AUTOSTART"
AI_SERVICE = Path(__file__).resolve().parents[3]


def _leader(**changes):
    return MagicMock(role=NodeRole.LEADER, **changes)


async def p2p_leader():
    leader = _leader(last_training_check=0, training_check_interval=0)
    leader.is_partition_readonly.return_value = False
    leader.training_coordinator.check_training_readiness.return_value = [
        {"job_type": "cmaes", "config_key": "hex8_2p", "total_games": 5}
    ]
    leader.training_coordinator.dispatch_training_job = AsyncMock()
    leader._check_training_idempotency.return_value = (True, "hash")
    # The mixin loads this name from a module that imports the mixin itself, so it may be missing here
    with patch.object(training_pipeline_mixin, "NodeRole", NodeRole, create=True):
        await TrainingPipelineMixin._check_and_trigger_training(leader)
    return leader.training_coordinator.dispatch_training_job.call_count


async def p2p_improvement_cycles():
    leader = _leader(last_improvement_cycle_check=0, improvement_cycle_check_interval=0)
    leader.improvement_cycle_manager.check_cmaes_needed.return_value = []
    leader.improvement_cycle_manager.state.cycles = {}
    with patch.object(training_pipeline_mixin, "NodeRole", NodeRole, create=True):
        await TrainingPipelineMixin._check_improvement_cycles(leader)
    return leader.improvement_cycle_manager.check_cmaes_needed.call_count


async def p2p_data_loop():
    loop = MagicMock(_start_training=AsyncMock(), _data_stats={"training_triggered": 0}, _file_kinds={})
    loop.config.auto_training_threshold_mb = 0
    loop._has_training_jobs.return_value = False
    loop._training_file_kind = AsyncMock(return_value=TrainingFileKind("square8", 2, "v3"))
    with tempfile.TemporaryDirectory() as folder:
        made_up = Path(folder, "made_up.npz")
        made_up.write_bytes(b"made up")
        loop._file_kinds[made_up] = None
        await DataManagementLoop._check_and_trigger_training(loop, Path(folder))
    return loop._start_training.call_count


async def p2p_validation_loop():
    registry, queue = MagicMock(), MagicMock()
    registry.get_models_needing_validation.return_value = [{"model_id": "m", "version": 1}]
    registry.get_unvalidated_models.return_value = []
    loop = ValidationLoop(
        is_leader=lambda: True, get_model_registry=lambda: registry, get_work_queue=lambda: queue,
        send_notification=None,
    )
    await loop._run_once()
    return queue.add_work.call_count


async def p2p_cmaes():
    coordinator = MagicMock()
    coordinator._get_gpu_workers.return_value = ["a", "b"]
    with patch.object(cmaes_coordinator, "safe_create_task"):
        await cmaes_coordinator.CMAESCoordinator.trigger_auto_cmaes(coordinator, "hex8", 2)
    return coordinator.create_job.call_count


async def p2p_tournament_vote():
    manager = MagicMock(
        _tournament_proposals={"p": {"status": "proposed", "votes": {"me": "approve"}, "proposed_at": time.time()}},
        _stats=SimpleNamespace(consensus_reached=0),
    )
    manager._orchestrator.peers = {}
    manager._orchestrator.node_id = "me"
    with patch.object(tournament_manager, "safe_create_task") as start:
        tournament_manager.TournamentManager.check_tournament_consensus(manager)
    return start.call_count


async def queue_filler():
    """It goes on with self-play while the setting is off."""
    queue = MagicMock()
    queue.get_queue_status.return_value = {"pending": [], "running": []}
    with patch.multiple(
        UnifiedQueuePopulator,
        _load_existing_elo=MagicMock(),
        _scale_queue_depth_to_cluster=MagicMock(),
        ensure_game_counts_loaded=MagicMock(),
        _count_claimable_workers=MagicMock(return_value=1),
        _check_backpressure=MagicMock(return_value=(BackpressureLevel.NONE, 1.0)),
        _is_training_ready=MagicMock(return_value=(True, 100_000)),
    ):
        filler = UnifiedQueuePopulator(
            config=QueuePopulatorConfig(board_types=["hex8", "square8"], player_counts=[2], min_queue_depth=10)
        )
        filler._targets["hex8_2p"].current_best_elo = 1700.0
        filler._targets["hex8_2p"].best_model_id = "made-up"
        filler._targets["square8_2p"].current_best_elo = 9000.0  # Has met its target
        filler.set_work_queue(queue)
        filler.populate()
    added = {call.args[0].work_type.value for call in queue.add_work.call_args_list}
    assert "selfplay" in added
    assert added - {"selfplay"} in (set(), {"training", "tournament", "hyperparam_sweep"})
    return len(added - {"selfplay"})


async def data_pipeline_training():
    pipeline = MagicMock()
    pipeline._get_board_config.return_value = ("hex8", 2)
    start = AsyncMock(return_value=SimpleNamespace(success=False, error="made up"))
    with patch("app.coordination.pipeline_triggers.PipelineTrigger") as trigger:
        trigger.return_value.trigger_training_after_export = start
        await PipelineTriggerMixin._auto_trigger_training(pipeline, 1, "made_up.npz")
    return start.call_count


async def data_pipeline_evaluation():
    pipeline = MagicMock()
    pipeline._get_board_config.return_value = ("hex8", 2)
    start = AsyncMock(return_value=SimpleNamespace(success=False, error="made up"))
    with patch("app.coordination.pipeline_triggers.get_pipeline_trigger") as trigger:
        trigger.return_value.trigger_evaluation_after_training = start
        await PipelineTriggerMixin._auto_trigger_evaluation(pipeline, 1, "made_up.pth")
    return start.call_count


async def feedback_loop():
    with patch.object(
        evaluation_feedback_mixin, "_safe_create_task", side_effect=lambda job, _context: job.close()
    ) as start:
        EvaluationFeedbackMixin._trigger_evaluation(MagicMock(), "hex8_2p", "made_up.pth")
        first = start.call_count
        EvaluationFeedbackMixin._retry_evaluation(MagicMock(), "hex8_2p", "made_up.pth", 1)
    assert start.call_count == 2 * first
    return first


async def model_lifecycle():
    with patch("app.coordination.work_queue.get_work_queue") as queue:
        asked = TrainingTrigger._trigger_evaluation_for_model(MagicMock(), "m", "hex8_2p")
    assert asked is queue.return_value.add_work.called
    return queue.return_value.add_work.call_count


async def _lifecycle_event(name, **details):
    lifecycle = MagicMock()
    p2p = MagicMock(trigger_training=AsyncMock(), schedule_evaluation=AsyncMock())
    integrate_lifecycle_with_p2p(lifecycle, p2p)
    callbacks = {call.args[0]: call.args[1] for call in lifecycle.register_callback.call_args_list}
    await callbacks[name](**details)
    return p2p.trigger_training.call_count + p2p.schedule_evaluation.call_count


async def p2p_integration_training():
    return await _lifecycle_event("training_triggered", reason="made up")


async def p2p_integration_evaluation():
    return await _lifecycle_event("model_promoted", stage="staging", model_id="m", version=1)


async def new_cluster_leader():
    """The leader still starts the data pipeline, which asks for itself."""
    programs = (DaemonType.DATA_PIPELINE, DaemonType.AUTO_PROMOTION, DaemonType.EVALUATION, DaemonType.TRAINING_TRIGGER)
    manager = AsyncMock(_daemons={program: SimpleNamespace(state=DaemonState.STOPPED) for program in programs})
    await DaemonEventHandlers(manager)._on_leader_elected(SimpleNamespace(payload={"leader_id": "me", "is_self": True}))
    started = [call.args[0] for call in manager.start.call_args_list]
    assert started[0] is DaemonType.DATA_PIPELINE
    return len(started) - 1


async def master_loop():
    controller = MagicMock(_states={"hex8_2p": SimpleNamespace(training_node=None)}, _trigger_training=AsyncMock())
    controller._check_training_readiness = AsyncMock(return_value=(True, ""))
    await MasterLoopController._check_training_opportunities(controller)
    return controller._trigger_training.call_count


async def integration_bridge_events():
    with (
        patch.object(integration_bridge, "subscribe") as subscribe,
        patch.object(integration_bridge, "_run_coroutine", side_effect=lambda job: job.close()) as start,
    ):
        integration_bridge.wire_p2p_integration_events(MagicMock())
        callbacks = {call.args[0]: call.args[1] for call in subscribe.call_args_list}
        callbacks[integration_bridge.EVENT_TRAINING_TRIGGERED](SimpleNamespace(payload={"reason": "made up"}))
    return start.call_count


async def p2p_comprehensive_evaluation():
    loop = ComprehensiveEvaluationLoop(get_role=lambda: "leader")
    models = MagicMock(enumerate_all_models=AsyncMock(return_value=[]))
    with patch.object(loop, "_get_enumerator", return_value=models), patch.object(loop, "_is_coordinator", return_value=False):
        await loop._run_once()
    return models.enumerate_all_models.call_count


async def resource_router():
    """It has to ask before it stops anything, too."""
    router = resource_aware_router
    node = router.NodeState(config=MagicMock(node_type="gpu_heavy"), is_reachable=True, is_gpu_idle=True, cmaes_running=True)
    with (
        patch.object(router, "get_all_node_states", return_value=[node]),
        patch.object(router, "wake_cpu_nodes", return_value=[]),
        patch.object(router, "stop_cpu_work_on_gpu_node") as stop,
        patch.object(router, "start_work_on_node", return_value=True) as start,
        patch.object(router.time, "sleep"),
    ):
        router.rebalance_cluster({})
        done = stop.call_count + start.call_count
        assert router.rebalance_cluster({}, dry_run=True) > 0
        assert stop.call_count + start.call_count == done
    return done


async def smart_router():
    router = smart_work_router
    node = router.NodeCapabilities(node_id="n", host="made-up", gpu_tier="heavy", is_gpu_idle=True)
    with (
        patch.object(router, "get_best_work_type", return_value="gpu_cmaes"),
        patch.object(router, "is_work_allowed", return_value=True),
        patch.object(router, "start_gpu_cmaes_on_node", return_value=True) as start,
        patch.object(router.time, "sleep"),
    ):
        router.rebalance_cluster([node])
        done = start.call_count
        assert router.rebalance_cluster([node], dry_run=True) > 0
        assert start.call_count == done
    return done


async def harvest():
    with tempfile.TemporaryDirectory() as folder:
        folders = {name: Path(folder, name) for name in ("data_dir", "harvest_dir", "training_dir", "log_dir")}
        harvester = periodic_harvest.PeriodicHarvester(periodic_harvest.HarvestConfig(**folders))
        harvester.metrics = MagicMock()
        with (
            patch.object(harvester, "_run_harvest", return_value=20_000),
            patch.object(harvester, "_merge_accumulated", return_value=(20_000, 20_000)),
            patch.object(harvester, "_trigger_training", return_value=1) as start,
        ):
            assert harvester.run().new_unique_games == 20_000
    return start.call_count


async def training_watcher():
    """The tournaments wait until somebody switches the setting on."""
    watcher = training_completion_watcher
    with (
        patch.object(watcher, "check_training_logs", return_value=[]),
        patch.object(watcher, "check_system_load", return_value=0.0),
        patch.object(watcher, "run_elo_tournament", return_value=True) as start,
    ):
        state = watcher.run_check({"pending_elo": ["hex8_2p"]})
    assert state["pending_elo"] == ([] if start.called else ["hex8_2p"])
    return start.call_count


async def promotion_script():
    """The models still count as new when somebody switches the setting on later."""
    script = MagicMock(shard_total=1)
    script.state.known_models = {}
    script.watcher.get_new_models.return_value = []
    check = unified_promotion_daemon.UnifiedPromotionDaemon.check_once
    check(script)
    done = script.watcher.get_new_models.call_count
    assert script._save_state.call_count == done
    check(script, dry_run=True)
    assert script.watcher.get_new_models.call_count == done + 1
    return done


ROUTES = [
    promotion_script,
    integration_bridge_events, p2p_comprehensive_evaluation, resource_router, smart_router, harvest, training_watcher,
    p2p_leader, p2p_improvement_cycles, p2p_data_loop, p2p_validation_loop, p2p_cmaes, p2p_tournament_vote,
    queue_filler, data_pipeline_training, data_pipeline_evaluation, feedback_loop, model_lifecycle,
    p2p_integration_training, p2p_integration_evaluation, new_cluster_leader, master_loop,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_a_route_starts_jobs_only_if_the_setting_is_on(route, monkeypatch):
    monkeypatch.setenv("RINGRIFT_SELFPLAY_AUTOSTART", "true")  # Isn't enough
    monkeypatch.delenv(SETTING, raising=False)
    assert await route() == 0
    monkeypatch.setenv(SETTING, "false")
    assert await route() == 0
    monkeypatch.setenv(SETTING, "true")
    assert await route() > 0


@pytest.mark.asyncio
async def test_a_person_can_still_start_a_training(monkeypatch):
    monkeypatch.delenv(SETTING, raising=False)
    job = SimpleNamespace(job_id="c1", worker_node="w", job_type="cmaes", status="running")
    node = TrainingControlHandlersMixin()
    node.role = NodeRole.LEADER
    node.training_coordinator = MagicMock(dispatch_training_job=AsyncMock(return_value=job))
    request = MagicMock(json=AsyncMock(return_value={"job_type": "cmaes"}), query={})
    answer = await node.handle_training_start(request)
    assert json.loads(answer.body)["success"] is True


def _setting_seen_by(command, monkeypatch):
    """What the setting says while a command that somebody started sets up the data pipeline."""
    monkeypatch.setenv(SETTING, "false")  # So that the test puts the old value back
    seen = []

    def set_up(*_args, **_kwargs):
        seen.append(training_autostart.may_autostart_training("The test"))
        raise SystemExit

    with pytest.raises(SystemExit):
        command(set_up)
    return seen


def test_the_training_loop_script_still_trains(monkeypatch):
    def command(set_up):
        arguments = SimpleNamespace(
            verbose=False, board_type="hex8", num_players=2, skip_selfplay=True, auto_promote=False, dry_run=False
        )
        with (
            patch.object(run_training_loop, "parse_args", return_value=arguments),
            patch.object(run_training_loop, "signal"),
            patch.object(run_training_loop, "bootstrap_pipeline", side_effect=set_up),
        ):
            run_training_loop.main()

    assert _setting_seen_by(command, monkeypatch) == [True]


def test_the_training_command_still_leads_to_an_evaluation(monkeypatch):
    training = types.ModuleType("app.training.train")
    training.run_cmaes_heuristic_optimization = training.train_model = MagicMock()
    monkeypatch.setitem(sys.modules, "app.training.train", training)

    def command(set_up):
        arguments = SimpleNamespace(enable_pipeline_auto_trigger=True)
        with (
            patch.object(train_cli, "parse_args", return_value=arguments),
            patch("app.coordination.coordination_bootstrap.bootstrap_coordination", side_effect=set_up),
        ):
            train_cli.main()

    assert _setting_seen_by(command, monkeypatch) == [True]


def test_the_log_says_once_what_is_off_and_how_to_switch_it_on(monkeypatch, caplog):
    monkeypatch.delenv(SETTING, raising=False)
    monkeypatch.setattr(training_autostart, "_reported", set())
    with caplog.at_level("INFO"):
        for route in ("One", "One", "Two"):
            assert not training_autostart.may_autostart_training(route)
    messages = [record.getMessage() for record in caplog.records]
    assert [message.split()[0] for message in messages] == ["One", "Two"]
    assert all(f"Set {SETTING}=true to switch it on" in message for message in messages)


def test_the_list_of_programs_names_real_programs():
    assert training_autostart.TRAINING_PROGRAMS.issubset(program.name for program in DaemonType)


def test_a_list_without_such_programs_asks_nothing(monkeypatch):
    monkeypatch.delenv(SETTING, raising=False)
    monkeypatch.setattr(training_autostart, "_reported", set())
    programs = [DaemonType.EVENT_ROUTER, DaemonType.AUTO_SYNC]
    assert training_autostart.without_training_programs(programs, "One") == programs
    assert not training_autostart._reported


def test_boot_files_ask_the_setting():
    """The files are only read."""
    for name in (
        "config/systemd/ringrift-training", "config/systemd/ringrift-evaluator", "systemd/ringrift-gauntlet",
    ):
        lines = (AI_SERVICE / f"{name}.service").read_text().splitlines()
        assert f'ExecCondition=/usr/bin/test "${{{SETTING}}}" = true' in lines
        assert "EnvironmentFile=/etc/ringrift/node.conf" in lines
