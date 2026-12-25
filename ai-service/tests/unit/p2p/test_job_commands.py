"""The commands with which the job queue starts self-play.

Stand-ins only: no process, daemon or network is started, and no game is played.
"""

from __future__ import annotations

import asyncio
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.queue_engine_modes import (
    GUMBEL_MODES,
    STARTED_ENGINE_MODES,
    engine_mode_refusal,
    missing_network,
)
from app.coordination.queue_strategies.population_work import QueuePopulationWorkMixin
from app.coordination.selfplay_engine_bandit import AVAILABLE_ENGINES
from app.training.selfplay_config import EngineMode, parse_selfplay_args
from scripts.p2p.config.selfplay_job_configs import DIVERSE_PROFILES
from scripts.p2p.managers.job_manager import JobManager
from scripts.p2p.managers.node_selector import NodeSelector
from scripts.p2p.managers.selfplay_scheduler import SelfplayScheduler
from scripts.p2p.selfplay_pauses import selfplay_pauses
from scripts.p2p.work_executors.selfplay_executor import execute_selfplay_work


@pytest.fixture(autouse=True)
def _autostart(monkeypatch):
    """These tests are about how self-play starts by itself, which is off by default."""
    monkeypatch.setenv("RINGRIFT_SELFPLAY_AUTOSTART", "true")

JOB = {"board_type": "hex8", "num_players": 3, "num_games": 5}


@pytest.fixture(autouse=True)
def no_pauses():
    selfplay_pauses.clear()
    yield
    selfplay_pauses.clear()


@pytest.fixture
def manager(tmp_path):
    manager = JobManager(
        ringrift_path=str(tmp_path),
        node_id="node",
        peers={},
        peers_lock=threading.Lock(),
        active_jobs={},
        jobs_lock=threading.Lock(),
    )
    with (
        patch.object(manager, "_get_script_path", side_effect=lambda name: str(Path(__file__).with_name(name))),
        patch("os.path.exists", return_value=True),
        patch.object(manager, "_check_disk_space", return_value=(True, "")),
        patch.object(manager, "_emit_task_event"),
    ):
        yield manager


@pytest.fixture
def start():
    """Stands in for the start of a process, which ends well at once."""
    process = SimpleNamespace(returncode=0, pid=1, communicate=AsyncMock(return_value=(b"", b"")))
    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)) as start:
        yield start


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["mixed", "mixed-opponents"])
async def test_the_script_accepts_a_mixed_job_and_stores_its_games(manager, start, mode):
    """--output could mean two options, so the script stopped at once."""
    assert await manager.run_gpu_selfplay_job(job_id="job", engine_mode=mode, **JOB)

    _python, script, *options = start.call_args.args
    assert Path(script).name == "selfplay.py"
    config = parse_selfplay_args(options)
    assert config.engine_mode is EngineMode.MIXED
    assert (config.board_type, config.num_players, config.num_games) == ("hex8", 3, 5)
    assert Path(config.record_db).parts[-3:] == ("hex8_3p", "job", "games.db")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, option", [("mixed", "--record-db"), ("heuristic", "--output-dir"), ("gumbel-mcts", "--db")])
async def test_a_repeated_job_leaves_the_games_of_its_first_attempt_alone(manager, start, mode, option):
    """The second attempt found the first one's database and stopped without playing."""
    folders = []
    with (
        patch.object(manager, "_check_yaml_gpu_config", return_value=True),
        patch("scripts.p2p.managers.job_manager.missing_network", return_value=None),
    ):
        for attempt in ("first", "second", "third"):
            assert await manager.run_gpu_selfplay_job(job_id="job", engine_mode=mode, **JOB)
            options = start.call_args.args
            path = Path(options[options.index(option) + 1])
            folder = path if option == "--output-dir" else path.parent
            assert list(folder.iterdir()) == []
            (folder / "games.db").write_text(attempt)
            folders.append(folder)

    assert [folder.name for folder in folders] == ["job", "job-2", "job-3"]
    assert len({folder.parent for folder in folders}) == 1
    assert [(folder / "games.db").read_text() for folder in folders] == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_a_link_to_a_missing_drive_is_an_error_and_not_an_endless_search(manager, start, tmp_path):
    """Making the folder then fails for every number."""
    folders = Path(manager._get_data_path("selfplay", "p2p_gpu"))
    folders.parent.mkdir(parents=True)
    folders.symlink_to(tmp_path / "missing drive")
    before = sorted(tmp_path.rglob("*"))
    with (
        patch("scripts.p2p.managers.job_manager.itertools.count", return_value=range(1, 10)),
        pytest.raises(OSError, match="Not starting job job: .* a drive that isn't mounted"),
    ):
        await manager.run_gpu_selfplay_job(job_id="job", engine_mode="mixed", **JOB)
    start.assert_not_called()
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.asyncio
async def test_a_job_that_is_running_here_is_not_started_again(manager, start):
    """The leader hands a job out again if it didn't hear that it was started."""
    go_on = asyncio.Event()

    async def play():
        await go_on.wait()
        return b"", b""

    start.return_value.communicate = play
    first = asyncio.create_task(manager.run_gpu_selfplay_job(job_id="job", engine_mode="mixed", **JOB))
    while "job" not in manager.active_jobs.get("selfplay", {}):
        await asyncio.sleep(0)
    assert await manager.run_gpu_selfplay_job(job_id="job", engine_mode="mixed", **JOB)
    assert start.call_count == 1

    go_on.set()
    assert await first
    # A finished job may be repeated
    assert await manager.run_gpu_selfplay_job(job_id="job", engine_mode="mixed", **JOB)
    assert start.call_count == 2


@pytest.mark.asyncio
async def test_a_job_that_is_not_started_leaves_no_folder(manager, start, tmp_path):
    assert not await manager.run_gpu_selfplay_job(job_id="job", engine_mode="no-such-player", **JOB)
    assert not [path for path in tmp_path.rglob("job*")]


@pytest.mark.asyncio
@pytest.mark.parametrize("board, games, mode, started", [
    ("square8", 500, "heuristic", True),
    ("hexagonal", 50, "heuristic", True),
    ("hexagonal", 500, "heuristic", False),
    ("no-such-board", 500, "heuristic", False),
    ("square8", 10, "mixed", True),
    ("hexagonal", 50, "mixed", False),  # Stores the positions before and after every move as well
])
async def test_a_job_starts_only_if_its_games_fit_on_the_disk(
    manager, start, monkeypatch, board, games, mode, started,
):
    """12 GB are free, and 10 of them must stay free."""
    monkeypatch.delenv("RINGRIFT_MIN_DISK_FREE_GB", raising=False)
    manager._check_disk_space.side_effect = partial(JobManager._check_disk_space, manager)
    monkeypatch.setattr("shutil.disk_usage", lambda _path: SimpleNamespace(free=12 * 1024**3))
    monkeypatch.setattr("scripts.p2p.managers.job_manager.get_optimal_batch_size", lambda **_: 10)
    done = await manager.run_gpu_selfplay_job(
        job_id="job", board_type=board, num_players=3, num_games=games, engine_mode=mode
    )
    assert done is start.called is started


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [None, "no network here"])
async def test_a_gumbel_job_starts_only_with_a_network(manager, start, reason):
    with (
        patch.object(manager, "_check_yaml_gpu_config", return_value=True),
        patch.object(manager, "_get_model_path_for_version", return_value=None),
        patch("scripts.p2p.managers.job_manager.missing_network", return_value=reason),
    ):
        done = await manager.run_gpu_selfplay_job(job_id="job", engine_mode="gumbel-mcts", **JOB)
    assert done is start.called is (reason is None)
    if reason:
        assert manager._emit_task_event.call_args.kwargs["error"] == reason


@pytest.mark.parametrize("board, file, found", [
    ("hex8", None, False),
    ("hex8", "canonical_hex8_3p.pth", True),
    ("hex8", "canonical_hex8_3p.pth.sha256", False),
    ("hex8", "canonical_hex8_2p.pth", False),
    ("hex8", "nnue/nnue_hex8_3p.pt", False),
    ("hex", "canonical_hexagonal_3p_v5-heavy.pth", True),
    ("square8", "ringrift_best_sq8_3p.pth", True),
    ("square19", "canonical_square8_3p.pth", False),
])
def test_the_network_must_be_for_the_board_and_the_players(tmp_path, monkeypatch, board, file, found):
    selector = "app.training.selfplay_model_selector"
    monkeypatch.setattr("app.config.queue_engine_modes._MODELS_DIR", tmp_path)
    monkeypatch.setattr(f"{selector}._MODELS_DIR", tmp_path)
    monkeypatch.setattr(f"{selector}.SelfplayModelSelector._get_latest_checkpoint", lambda self: None)
    if file:
        (tmp_path / file).parent.mkdir(exist_ok=True)
        (tmp_path / file).write_bytes(b"x")
    reason = missing_network(board, 3)
    assert (reason is None) is found
    assert found or "no network for" in reason


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["heuristic", "heuristic-only"])
async def test_a_heuristic_job_uses_the_evaluation(manager, start, mode):
    """Without --use-heuristic the simulator prefers moves near the centre and evaluates nothing."""
    assert await manager.run_gpu_selfplay_job(job_id="job", engine_mode=mode, **JOB)

    _python, script, *options = start.call_args.args
    assert script.endswith("run_gpu_selfplay.py")
    assert options[options.index("--engine-mode") + 1] == "heuristic-only"
    assert "--use-heuristic" in options
    assert "--use-policy" not in options


@pytest.mark.asyncio
async def test_the_program_with_the_simplified_board_is_not_started(manager, start, caplog):
    work = {"work_id": "w"}
    with patch("scripts.p2p.managers.work_discovery_manager._is_selfplay_enabled_for_node", return_value=True):
        assert not await execute_selfplay_work(work, JOB | {"engine_mode": "multigame-gumbel"}, manager, MagicMock())

    start.assert_not_called()
    assert "selfplay_failed_at_start" in work["error"]
    (event,) = manager._emit_task_event.call_args_list
    assert event.args[0] == "TASK_FAILED"
    assert "simplified board" in event.kwargs["error"]
    assert event.kwargs["error"] in caplog.text


@pytest.mark.asyncio
async def test_a_failed_job_reports_the_end_of_its_log(manager, start):
    log = b"INFO still fine\n" * 100 + b"error: the reason\n"
    start.return_value.returncode = 2
    start.return_value.communicate.return_value = (b"", log)
    assert not await manager.run_gpu_selfplay_job(job_id="job", engine_mode="mixed", **JOB)

    failed = manager._emit_task_event.call_args
    assert failed.args[0] == "TASK_FAILED"
    assert failed.kwargs["error"].endswith("error: the reason")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["maxn", "random", "nnue-guided", "mcts", "gnn", "nn-vs-mcts", "no-such-player"])
async def test_a_name_without_a_starter_is_refused(manager, start, mode):
    """Such jobs played near-random moves or the Gumbel search, without an error."""
    assert not await manager.run_gpu_selfplay_job(job_id="job", engine_mode=mode, **JOB)

    start.assert_not_called()
    (event,) = manager._emit_task_event.call_args_list
    assert event.args[0] == "TASK_FAILED"
    assert event.kwargs["error"].startswith(f"engine mode '{mode}' is refused: ")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", sorted(STARTED_ENGINE_MODES))
async def test_every_accepted_name_starts_its_program(manager, start, mode):
    with patch.object(manager, "_check_yaml_gpu_config", return_value=True):  # as on a computer with a GPU
        assert await manager.run_gpu_selfplay_job(job_id="job", engine_mode=mode, **JOB)

    script = Path(start.call_args.args[1]).name
    if "mixed" in mode:
        assert script == "selfplay.py"
    elif "heuristic" in mode:
        assert script == "store_run_gpu_selfplay.py"
    else:
        assert script == "generate_gumbel_selfplay.py"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", sorted(GUMBEL_MODES))
async def test_a_gumbel_job_without_a_graphics_card_becomes_a_heuristic_one(manager, start, mode):
    torch = MagicMock()
    torch.cuda.is_available.return_value = torch.backends.mps.is_available.return_value = False
    with (
        patch.dict("sys.modules", {"torch": torch}),
        patch.object(manager, "_check_yaml_gpu_config", return_value=False),
    ):
        assert await manager.run_gpu_selfplay_job(job_id="job", engine_mode=mode, **JOB)
    assert Path(start.call_args.args[1]).name == "store_run_gpu_selfplay.py"


def test_every_list_knows_that_gumbel_needs_a_graphics_card():
    for owner in (JobManager, NodeSelector, SelfplayScheduler):
        assert owner.GPU_REQUIRED_ENGINE_MODES >= GUMBEL_MODES
        assert not owner.GPU_REQUIRED_ENGINE_MODES & {"heuristic", "heuristic-only", "mixed"}


def test_the_lists_for_queued_jobs_have_only_accepted_names():
    mixes = [
        SelfplayScheduler.LARGE_BOARD_ENGINE_MIX,
        SelfplayScheduler.LARGE_BOARD_ENGINE_MIX_CPU,
        SelfplayScheduler.STANDARD_BOARD_ENGINE_MIX,
        SelfplayScheduler.STANDARD_BOARD_ENGINE_MIX_CPU,
        QueuePopulationWorkMixin._ENGINE_MODES_2P,
        QueuePopulationWorkMixin._ENGINE_MODES_MP,
    ]
    names = {entry[0] for mix in mixes for entry in mix}
    names |= {profile["engine_mode"] for profile in DIVERSE_PROFILES}
    names |= set(AVAILABLE_ENGINES)
    assert not {name for name in names if engine_mode_refusal(name)}
