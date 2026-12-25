"""Graphics card jobs store their games in a database of their own, or fail with a message.

Stand-ins only: the simulator is replaced, no game is played, and no process, daemon or network is started.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import slurm_backend
from app.coordination.unified_scheduler import JobType, UnifiedJob, UnifiedScheduler
from app.db.game_replay import GameReplayDB
from app.training.selfplay_config import create_argument_parser
from app.utils.game_discovery import GameDiscovery
from scripts import store_run_gpu_selfplay as script
from scripts.p2p.managers.job_manager import JobManager
from scripts.p2p.orchestrators.process_spawner_orchestrator import ProcessSpawnerOrchestrator
from scripts.p2p.selfplay_pauses import selfplay_pauses

SCRIPT = Path(script.__file__)
# The first turns of a recorded game
MOVES = json.loads((SCRIPT.parents[2] / "tests/fixtures/py-differential/games.json").read_text())[0]["moves"][:8]
GAME = {"board_type": "square8", "num_players": 2, "moves": MOVES}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the script with a simulator that only writes the given games. Return what the simulator was given."""

    def run(*games: dict, options: tuple[str, ...] = ()) -> list[str]:
        given = []

        def simulator() -> None:
            given.extend(sys.argv[1:])
            if games:
                file = tmp_path / f"games_square8_2p_{games[0]['game_id']}.jsonl"
                file.write_text("".join(json.dumps(game) + "\n" for game in games))

        monkeypatch.setattr(script.run_gpu_selfplay, "main", simulator)
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output-dir", str(tmp_path), *options])
        script.main()
        return given

    return run


def _stored(folder: Path) -> int:
    with GameReplayDB(str(folder / "games.db")) as db:
        return db.get_game_count()


def test_all_new_games_are_stored_and_the_file_stays(tmp_path, run, capsys):
    (tmp_path / "games_square8_2p_earlier.jsonl").write_text("not of this run")
    given = run(GAME | {"game_id": "a"}, GAME | {"game_id": "b"}, options=("--board", "square8", "--seed", "3"))
    assert given == ["--output-dir", str(tmp_path), "--board", "square8", "--seed", "3"]
    assert _stored(tmp_path) == 2
    assert len((tmp_path / "games_square8_2p_a.jsonl").read_text().splitlines()) == 2
    # The job queue logs this line
    assert re.search(r"^Stored 2 games in .*games\.db\. Playing took \d+ s, storing \d+ s$", capsys.readouterr().out, re.M)


def test_an_existing_database_is_not_touched_and_nothing_is_played(tmp_path, run):
    database = tmp_path / "games.db"
    database.write_bytes(b"other games")
    with pytest.raises(SystemExit, match="exists already"):
        run(GAME | {"game_id": "a"})
    assert [file.name for file in tmp_path.iterdir()] == ["games.db"]
    assert database.read_bytes() == b"other games"

    # Made by another job while the games were played
    with pytest.raises(FileExistsError):
        script.store_games([], database)
    assert database.read_bytes() == b"other games"


def test_a_game_that_cannot_be_stored_fails_the_job(tmp_path, run, capsys):
    with pytest.raises(SystemExit, match="Only 1 of 2 games could be stored"):
        run(GAME | {"game_id": "a"}, GAME | {"game_id": "b", "initial_state": {"board": None}})
    assert _stored(tmp_path) == 1
    assert "Failed to parse initial_state for b" in capsys.readouterr().err  # The queue reads no other output


def test_a_run_without_games_fails_and_leaves_no_database(tmp_path, run):
    with pytest.raises(SystemExit, match="wrote no games"):
        run()
    assert not list(tmp_path.iterdir())


def test_an_endless_run_is_refused(run, capsys):
    with pytest.raises(SystemExit) as stopped:
        run(options=("--continuous",))
    assert stopped.value.code == 2
    assert "never be stored" in capsys.readouterr().err


async def _job_queue(root: Path, board: str) -> list[str]:
    manager = JobManager(
        ringrift_path=str(root), node_id="node", peers={}, peers_lock=threading.Lock(),
        active_jobs={}, jobs_lock=threading.Lock(),
    )
    process = SimpleNamespace(returncode=0, pid=1, communicate=AsyncMock(return_value=(b"", b"")))
    with (
        patch.object(manager, "_get_script_path", side_effect=lambda name: str(SCRIPT.with_name(name))),
        patch.object(manager, "_check_disk_space", return_value=(True, "")),
        patch.object(manager, "_emit_task_event"),
        patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)) as start,
    ):
        assert await manager.run_gpu_selfplay_job(
            job_id="job", board_type=board, num_players=3, num_games=5, engine_mode="heuristic-only"
        )
    return list(start.call_args.args)


async def _spawner(root: Path, board: str) -> list[str]:
    p2p = MagicMock(node_id="node", ringrift_path=str(root), job_coordination_manager=None)
    spawner = ProcessSpawnerOrchestrator(p2p)
    with (
        patch.object(spawner, "_get_script_path", side_effect=lambda name: str(SCRIPT.with_name(name))),
        patch.object(spawner, "_spawn_and_track_job", return_value=(SimpleNamespace(), MagicMock())) as start,
        patch.object(spawner, "_watch_selfplay_start", AsyncMock()),
        patch.object(spawner, "_monitor_selfplay_process", AsyncMock()),
        patch.object(spawner, "_auto_select_gpu", return_value="0"),
    ):
        assert await spawner._start_selfplay_job("job", "gpu_selfplay", board, 3, "heuristic")
    options = start.call_args.kwargs
    assert str(options["output_dir"]) in options["cmd"]
    return options["cmd"]


async def _slurm(_root: Path, board: str) -> list[str]:
    backend = MagicMock(submit_job=AsyncMock(return_value=1))
    with patch.object(slurm_backend, "get_slurm_backend", return_value=backend):
        await slurm_backend.submit_gpu_selfplay_job(board, 3, 5)
    return shlex.split(backend.submit_job.call_args.args[0].command)


async def _scheduler(root: Path, board: str) -> list[str]:
    scheduler = UnifiedScheduler(
        db_path=str(root / "jobs.db"), enable_slurm=False, enable_vast=False, enable_p2p=False
    )
    job = UnifiedJob(name="job", job_type=JobType.GPU_SELFPLAY, config={"board_type": board, "num_players": 3})
    return shlex.split(scheduler._build_command(job))


@pytest.mark.asyncio
@pytest.mark.parametrize("board", ["hex8", "hexagonal"])
@pytest.mark.parametrize("starter", [_job_queue, _spawner, _slurm, _scheduler])
async def test_every_starter_stores_the_games_where_the_export_looks(starter, board, tmp_path):
    selfplay_pauses.clear()
    _python, started, *options = await starter(tmp_path, board)
    assert Path(started).name == SCRIPT.name
    assert SCRIPT.with_name(Path(started).name).is_file()

    config, _simulator_only = create_argument_parser(include_gpu=True).parse_known_args(options)
    assert (config.board, config.num_players) == (board, 3)
    database = tmp_path / config.output_dir / "games.db"  # An absolute folder stays as it is
    database.parent.mkdir(parents=True, exist_ok=True)
    with GameReplayDB(str(database)):
        pass
    root = tmp_path / "ai-service" if tmp_path / "ai-service" in database.parents else tmp_path
    (found,) = GameDiscovery(root).find_all_databases()
    assert found.path == database
    assert found.is_central or (found.board_type, found.num_players) == (board, 3)


@pytest.mark.asyncio
async def test_two_slurm_jobs_never_share_a_folder(tmp_path):
    with patch.object(slurm_backend.time, "time", return_value=1.0):
        assert await _slurm(tmp_path, "hex8") != await _slurm(tmp_path, "hex8")
