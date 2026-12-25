"""Cluster training of the small (NNUE) networks is refused before anything starts.

The job saved the small network under the big network's file name.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config import nnue_cluster_training
from app.config.nnue_cluster_training import NNUE_CLUSTER_TRAINING_MESSAGE
from app.coordination.nnue_training_daemon import NNUETrainingConfig, NNUETrainingDaemon
from scripts import auto_training_trigger, smart_work_router
from scripts.p2p.handlers import training_control
from scripts.p2p.handlers.jobs_api import JobsApiHandlersMixin
from scripts.p2p.handlers.training_control import NodeRole, TrainingControlHandlersMixin
from scripts.p2p.managers.training_coordinator import TrainingCoordinator
from scripts.p2p.mixins import training_pipeline_mixin
from scripts.p2p.mixins.training_pipeline_mixin import TrainingPipelineMixin
from scripts.p2p.models import TrainingThresholds


@pytest.fixture(autouse=True)
def _fresh_reports(monkeypatch):
    monkeypatch.setenv("RINGRIFT_TRAINING_AUTOSTART", "true")  # Even then the small networks aren't trained
    monkeypatch.setattr(nnue_cluster_training, "_reported_callers", set())


def _request(body: dict) -> MagicMock:
    request = MagicMock()
    request.json = AsyncMock(return_value=body)
    request.query = {}
    return request


def _assert_refused(response, status: int = 200) -> None:
    body = json.loads(response.body)
    assert response.status == status
    assert body["success"] is False
    assert body["blocked"] is True
    assert body["error"] == NNUE_CLUSTER_TRAINING_MESSAGE


def _coordinator(tmp_path, jobs: dict) -> TrainingCoordinator:
    manifest = SimpleNamespace(by_board_type={"hex8_2p": {"total_games": 50_000}})
    return TrainingCoordinator(
        ringrift_path=tmp_path,
        get_cluster_data_manifest=lambda: manifest,
        get_training_jobs=lambda: jobs,
        get_training_lock=lambda: threading.Lock(),
        get_peers=dict,
        get_peers_lock=lambda: threading.Lock(),
        get_self_info=lambda: SimpleNamespace(has_gpu=True, gpu_name="made-up"),
        training_thresholds=TrainingThresholds(),
    )


NNUE_JOB = {
    "job_type": "nnue",
    "board_type": "hex8",
    "num_players": 2,
    "config_key": "hex8_2p",
    "total_games": 50_000,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [True, False])
async def test_worker_refuses_and_leaves_the_big_network_alone(tmp_path, monkeypatch, flag):
    """Also with the flag off: it alone must not bring the old job back."""
    monkeypatch.setattr(training_control, "NNUE_CLUSTER_TRAINING_BLOCKED", flag)
    start = AsyncMock()
    monkeypatch.setattr("asyncio.create_subprocess_exec", start)
    big_network = tmp_path / "models" / "canonical_hex8_2p.pth"
    big_network.parent.mkdir()
    big_network.write_bytes(b"big network")
    (tmp_path / "data" / "selfplay").mkdir(parents=True)
    (tmp_path / "data" / "selfplay" / "hex8_2p.db").write_bytes(b"made up")
    before = sorted(tmp_path.rglob("*"))

    node = TrainingControlHandlersMixin()
    node._get_ai_service_path = lambda: str(tmp_path)
    node.get_data_directory = lambda: tmp_path / "data"
    request = _request({"job_id": "j1", "board_type": "hex8", "num_players": 2})

    _assert_refused(await node.handle_nnue_start(request))
    start.assert_not_called()
    assert sorted(tmp_path.rglob("*")) == before
    assert big_network.read_bytes() == b"big network"


@pytest.mark.asyncio
async def test_leader_endpoints_refuse_small_networks_but_not_cmaes():
    job = SimpleNamespace(job_id="c1", worker_node="w", job_type="cmaes", status="running")
    node = TrainingControlHandlersMixin()
    node.role = NodeRole.LEADER
    node.training_coordinator = MagicMock(dispatch_training_job=AsyncMock(return_value=job))

    _assert_refused(await node.handle_training_start(_request({"board_type": "hex8"})))
    _assert_refused(await node.handle_training_trigger(_request({"config_key": "hex8_2p"})))
    node.training_coordinator.dispatch_training_job.assert_not_called()

    answer = await node.handle_training_start(_request({"job_type": "cmaes"}))
    assert json.loads(answer.body) == {"success": True, "job_id": "c1", "worker": "w"}


@pytest.mark.asyncio
async def test_jobs_api_refuses_small_networks():
    node = MagicMock()
    node._is_leader.return_value = True
    node.training_coordinator.dispatch_training_job = AsyncMock()

    answer = await JobsApiHandlersMixin.handle_api_jobs_submit(node, _request({"job_type": "nnue"}))

    _assert_refused(answer, status=400)
    node.training_coordinator.dispatch_training_job.assert_not_called()


@pytest.mark.asyncio
async def test_coordinator_neither_plans_nor_sends_the_job(tmp_path, caplog):
    jobs: dict = {}
    coordinator = _coordinator(tmp_path, jobs)

    assert [job["job_type"] for job in coordinator.check_training_readiness()] == ["cmaes"]
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert await coordinator.dispatch_training_job(dict(NNUE_JOB)) is None
    assert jobs == {}
    assert caplog.text.count(NNUE_CLUSTER_TRAINING_MESSAGE) == 1


@pytest.mark.asyncio
async def test_periodic_checks_do_not_ask(monkeypatch):
    # The mixin loads this name from a module that imports the mixin itself, so it is missing here
    monkeypatch.setattr(training_pipeline_mixin, "NodeRole", NodeRole, raising=False)
    monkeypatch.setattr("random.random", lambda: 0.0)
    node = MagicMock()
    node.role = "follower"
    node.leader_id = None
    node.last_leader_seen = 0.0
    node.last_local_training_fallback = 0.0
    node.training_coordinator.dispatch_training_job = AsyncMock()
    await TrainingPipelineMixin._check_local_training_fallback(node)
    node.sync_planner.collect_local_manifest_cached.assert_not_called()
    node.training_coordinator.dispatch_training_job.assert_not_called()

    node.role = NodeRole.LEADER
    node.last_improvement_cycle_check = 0.0
    node.improvement_cycle_check_interval = 0.0
    node.improvement_cycle_manager.check_cmaes_needed.return_value = []
    node.improvement_cycle_manager.state.cycles = {}
    await TrainingPipelineMixin._check_improvement_cycles(node)
    node.improvement_cycle_manager.check_training_needed.assert_not_called()
    node.improvement_cycle_manager.check_cmaes_needed.assert_called_once()


@pytest.mark.asyncio
async def test_daemon_does_not_start_or_record_a_training(tmp_path, monkeypatch):
    daemon = NNUETrainingDaemon(NNUETrainingConfig(state_path=tmp_path / "state.json"))
    daemon._current_game_counts = {"hex8_2p": 50_000}
    monkeypatch.setattr(daemon, "_refresh_game_counts", AsyncMock())
    run = AsyncMock()
    monkeypatch.setattr(daemon, "_run_training", run)

    await daemon._run_cycle()

    run.assert_not_called()
    assert daemon._state.active_trainings == {}
    assert daemon._state.training_history == []


def test_scripts_do_not_send_requests(monkeypatch):
    def no_request(*_args, **_kwargs):
        raise AssertionError("a request was sent")

    def no_sleep(_seconds):
        raise AssertionError("the script kept running")

    monkeypatch.setattr(smart_work_router, "http_post", no_request)
    assert smart_work_router.trigger_training_on_node("n1", "hex8", 2) is False

    monkeypatch.setattr(auto_training_trigger, "http_get", no_request)
    monkeypatch.setattr(auto_training_trigger, "http_post", no_request)
    monkeypatch.setattr(time, "sleep", no_sleep)
    monkeypatch.setattr("sys.argv", ["auto_training_trigger.py", "--daemon"])
    auto_training_trigger.main()
