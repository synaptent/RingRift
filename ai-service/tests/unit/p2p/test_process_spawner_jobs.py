"""Jobs that a node starts for itself: their program, their label and their id.

Stand-ins only: no process, daemon or network is started, and no game is played.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.queue_engine_modes import GUMBEL_MODES, MIXED_MODES, STARTED_ENGINE_MODES
from app.training.selfplay_config import create_argument_parser
from scripts.p2p.handlers.jobs_api import JobsApiHandlersMixin
from scripts.p2p.managers.job_manager import JobManager
from scripts.p2p.models import ClusterJob
from scripts.p2p.network import JobSnapshot
from scripts.p2p.orchestrators.process_spawner_orchestrator import ProcessSpawnerOrchestrator
from scripts.p2p.selfplay_pauses import FAILURES_BEFORE_PAUSE, selfplay_pauses
from scripts.p2p.types import JobType


@pytest.fixture(autouse=True)
def no_pauses():
    selfplay_pauses.clear()
    yield
    selfplay_pauses.clear()


@pytest.fixture
def spawner(tmp_path):
    p2p = MagicMock(ringrift_path=str(tmp_path), node_id="node", local_jobs={}, job_coordination_manager=None)
    spawner = ProcessSpawnerOrchestrator(p2p)
    with (
        patch.object(spawner, "_local_selfplay_allowed", return_value=True),
        patch.object(spawner, "_get_ai_service_path", return_value=str(tmp_path)),
        patch.object(spawner, "_get_script_path", side_effect=lambda name: name),
        patch.object(spawner, "_auto_select_gpu", return_value="0"),
        patch.object(spawner, "_node_has_gpu", return_value=True),
        patch.object(spawner, "_load_distributed_hosts", return_value={}),
        patch.object(spawner, "_monitor_selfplay_process", AsyncMock()),
        patch("scripts.p2p.orchestrators.process_spawner_orchestrator.HAS_SAFEGUARDS", False),
        patch("scripts.p2p.orchestrators.process_spawner_orchestrator.missing_network", return_value=None),
    ):
        p2p.selfplay_scheduler.get_config_elo.return_value = 1200.0
        yield spawner


def _started(spawner):
    return patch.object(spawner, "_spawn_selfplay_job", return_value=(SimpleNamespace(), MagicMock()))


async def _job_manager_command(tmp_path, mode):
    manager = JobManager(
        ringrift_path=str(tmp_path), node_id="node", peers={}, peers_lock=MagicMock(), active_jobs={}, jobs_lock=MagicMock()
    )
    process = MagicMock(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))
    with (
        patch.object(manager, "_get_script_path", side_effect=lambda name: name),
        patch.object(manager, "_check_disk_space", return_value=(True, "")),
        patch.object(manager, "_check_yaml_gpu_config", return_value=True),
        patch.object(manager, "_emit_task_event"),
        patch("os.path.exists", return_value=True),
        patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)) as start,
    ):
        await manager.run_gpu_selfplay_job(
            job_id="job", board_type="hex8", num_players=2, num_games=5, engine_mode=mode
        )
    return list(start.call_args.args)


def _player(command):
    """The program and the options that decide who plays."""
    _python, script, *options = command
    mode = options[options.index("--engine-mode") + 1] if "--engine-mode" in options else None
    return script, mode, "--use-heuristic" in options


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", sorted(STARTED_ENGINE_MODES))
async def test_both_starters_use_the_same_program_for_a_name(spawner, tmp_path, mode):
    with _started(spawner) as start:
        assert await spawner.start_local_job("hybrid_selfplay", board_type="hex8", engine_mode=mode)
    job = start.call_args.kwargs
    assert _player(job["cmd"]) == _player(await _job_manager_command(tmp_path, mode))
    kind = "gumbel-mcts" if mode in GUMBEL_MODES else "mixed" if mode in MIXED_MODES else "heuristic-only"
    assert job["engine_mode"] == kind
    (tracked,) = spawner._p2p.selfplay_scheduler.track_diversity.call_args.args
    assert tracked["engine_mode"] == kind


@pytest.mark.asyncio
@pytest.mark.parametrize("job_type", ["gumbel_selfplay", JobType.GUMBEL_SELFPLAY])
async def test_a_started_job_can_be_stored(spawner, job_type):
    with _started(spawner) as start:
        assert await spawner.start_local_job(job_type, board_type="hex8")
    job = ClusterJob(job_id="job", job_type=start.call_args.kwargs["job_type"], node_id="node")
    snapshot = JobSnapshot()
    snapshot.update({"job": job})
    assert snapshot.get_snapshot()["job"]["job_type"] == "gumbel_selfplay"
    assert ClusterJob.from_dict(job.to_dict()) == job


@pytest.mark.asyncio
async def test_an_unknown_job_type_starts_nothing(spawner, caplog):
    with _started(spawner) as start:
        assert await spawner.start_local_job("no_such_job") is None
    start.assert_not_called()
    assert "Unknown job type: no_such_job" in caplog.text


@pytest.mark.asyncio
async def test_the_simulator_and_the_mixed_program_know_their_options(spawner):
    for mode in ("heuristic", "mixed"):
        with _started(spawner) as start:
            await spawner.start_local_job("gpu_selfplay", board_type="hexagonal", num_players=3, engine_mode=mode)
        options = start.call_args.kwargs["cmd"][2:]
        parsed = create_argument_parser(include_gpu=True).parse_args([o for o in options if o != "--use-heuristic"])
        assert (parsed.board, parsed.num_players) == ("hexagonal", 3)
        assert parsed.engine_mode == start.call_args.kwargs["engine_mode"]


@pytest.mark.asyncio
@pytest.mark.parametrize("job_type, has_card, label, devices", [
    ("gumbel_selfplay", True, "gumbel-mcts", "0"),
    ("gumbel_selfplay", False, "heuristic-only", "0"),
    ("cpu_selfplay", True, "heuristic-only", ""),
])
async def test_a_gumbel_job_without_a_graphics_card_becomes_a_heuristic_one(
    spawner, monkeypatch, job_type, has_card, label, devices
):
    monkeypatch.delenv("RINGRIFT_IS_COORDINATOR", raising=False)
    with patch.object(spawner, "_node_has_gpu", return_value=has_card), _started(spawner) as start:
        await spawner.start_local_job(job_type, board_type="hex8", engine_mode="gumbel-mcts")
    assert start.call_args.kwargs["engine_mode"] == label
    assert start.call_args.kwargs["cuda_visible_devices"] == devices


@pytest.mark.asyncio
async def test_a_gumbel_job_without_a_network_starts_nothing(spawner, tmp_path, caplog):
    with (
        patch("scripts.p2p.orchestrators.process_spawner_orchestrator.missing_network", return_value="no network here"),
        _started(spawner) as start,
    ):
        assert await spawner.start_local_job("selfplay", board_type="hex", engine_mode="gumbel-mcts") is None
        start.assert_not_called()
        assert not list(tmp_path.iterdir())
        assert "no network here" in caplog.text
        # The job manager's event asks other nodes for the network
        [asked] = spawner._p2p.job_manager._emit_model_not_found.call_args_list
        assert asked.args[:2] == ("hexagonal", 2)
        assert await spawner.start_local_job("selfplay", board_type="hex", engine_mode="heuristic")


@pytest.mark.asyncio
async def test_a_network_for_two_players_starts_no_job_for_three(spawner, tmp_path, monkeypatch):
    from app.config.queue_engine_modes import missing_network

    models = tmp_path / "models"
    models.mkdir()
    (models / "canonical_hex8_2p.pth").write_bytes(b"x")
    selector = "app.training.selfplay_model_selector"
    monkeypatch.setattr("app.config.queue_engine_modes._MODELS_DIR", models)
    monkeypatch.setattr(f"{selector}._MODELS_DIR", models)
    monkeypatch.setattr(f"{selector}.SelfplayModelSelector._get_latest_checkpoint", lambda self: None)
    with (
        patch("scripts.p2p.orchestrators.process_spawner_orchestrator.missing_network", missing_network),
        _started(spawner) as start,
    ):
        assert await spawner.start_local_job("selfplay", "hex8", 3, "gumbel-mcts") is None
        start.assert_not_called()
        assert await spawner.start_local_job("selfplay", "hex8", 2, "gumbel-mcts")


@pytest.mark.asyncio
async def test_a_missing_network_is_not_searched_in_every_round(spawner):
    search = MagicMock(return_value="no network here")
    with patch("scripts.p2p.orchestrators.process_spawner_orchestrator.missing_network", search), _started(spawner) as start:
        for _ in range(10):
            assert await spawner.start_local_job("selfplay", board_type="hex8", engine_mode="gumbel-mcts") is None
        assert search.call_count == FAILURES_BEFORE_PAUSE
        search.return_value = None
        assert await spawner.start_local_job("selfplay", board_type="square8", engine_mode="gumbel-mcts")
    assert start.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["nn-only", "gpu", "maxn", "random", "", "unheard-of"])
async def test_a_name_without_a_player_starts_nothing(spawner, tmp_path, caplog, mode):
    with _started(spawner) as start:
        assert await spawner.start_local_job("selfplay", board_type="hex8", engine_mode=mode) is None
    start.assert_not_called()
    assert not list(tmp_path.iterdir())
    assert f"'{mode}' is refused" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("setting, starts", [(None, 0), ("false", 0), ("true", 3)])
async def test_a_node_starts_games_for_itself_only_if_the_setting_is_on(spawner, monkeypatch, setting, starts):
    monkeypatch.delenv("RINGRIFT_IS_COORDINATOR", raising=False)
    monkeypatch.delenv("RINGRIFT_SELFPLAY_AUTOSTART", raising=False)
    if setting:
        monkeypatch.setenv("RINGRIFT_SELFPLAY_AUTOSTART", setting)
    p2p = spawner._p2p
    p2p.configure_mock(leader_id="", peers={}, _last_local_job_manage=0, peers_lock=None)
    p2p.self_info = SimpleNamespace(
        disk_percent=0, memory_percent=0, selfplay_jobs=0, has_gpu=True, gpu_name="H100"
    )
    for name in ("_update_self_info_async", "_emit_batch_scheduled", "_emit_batch_dispatched"):
        setattr(p2p, name, AsyncMock())
    p2p._start_local_job = spawner.start_local_job
    p2p.selfplay_scheduler.get_target_jobs_for_node.return_value = 5
    p2p.selfplay_scheduler.pick_weighted_config.return_value = {"board_type": "hex8", "num_players": 2}
    with _started(spawner) as start:
        assert await spawner.manage_local_jobs_decentralized() == starts
    assert start.call_count == starts
    assert p2p._emit_batch_scheduled.called is bool(starts)


@pytest.mark.asyncio
@pytest.mark.parametrize("job_id, starts", [
    ("selfplay-node.1-1766000000_gpu0", True),
    ("a/b", False), ("..", False), (".hidden", False), ("a b", False), ("a\n", False),
])
async def test_a_job_id_must_be_usable_as_a_folder_name(spawner, job_id, starts):
    with patch.object(spawner, "_start_selfplay_job", AsyncMock(return_value="job")) as start:
        job = await spawner.start_local_job("gpu_selfplay", board_type="hex8", job_id=job_id)
    assert (job == "job") is start.called is starts


@pytest.mark.asyncio
@pytest.mark.parametrize("handle", ["handle_api_jobs_submit", "handle_start_job"])
@pytest.mark.parametrize("mode, status", [("maxn", 400), ("gumbel-mcts", 200)])
async def test_the_web_calls_give_the_reason(handle, mode, status):
    handler = JobsApiHandlersMixin()
    handler._start_local_job = AsyncMock(return_value={"job_id": "job"})
    handler._is_leader = lambda: True
    body = {"job_type": "selfplay", "board_type": "hex8", "num_players": 2, "engine_mode": mode}
    response = await getattr(handler, handle)(MagicMock(json=AsyncMock(return_value=body)))
    assert response.status == status, response.text
    assert handler._start_local_job.called is (status == 200)
    assert ("'maxn' is refused" in response.text) is (status == 400)


@pytest.mark.asyncio
async def test_a_second_training_leaves_the_model_of_the_first_alone(spawner, tmp_path):
    (tmp_path / "data" / "training").mkdir(parents=True)
    (tmp_path / "data" / "training" / "hex8_2p.npz").write_bytes(b"data")
    with patch.object(spawner, "_spawn_and_track_job", return_value=(SimpleNamespace(), MagicMock())) as start:
        for _ in range(2):
            assert await spawner._start_training_job("job-1", JobType.TRAINING, "hex8", 2)

    commands = [call.kwargs["cmd"] for call in start.call_args_list]
    paths = [command[command.index("--save-path") + 1] for command in commands]
    assert len(set(paths)) == 2
    assert all(path.startswith("models/candidate_hex8_2p_job-job-1-") for path in paths)
