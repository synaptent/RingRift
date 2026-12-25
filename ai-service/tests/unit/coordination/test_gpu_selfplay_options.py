"""Which moves the simulator's games get when Slurm or the unified scheduler starts them.

Nothing is started: the backends are stand-ins, and only the commands are read.
"""

from __future__ import annotations

import shlex
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import slurm_backend, unified_scheduler
from app.training.selfplay_config import create_argument_parser


async def _by_slurm(tmp_path, **asked):
    backend = MagicMock(submit_job=AsyncMock(return_value=1))
    with patch.object(slurm_backend, "get_slurm_backend", return_value=backend):
        await slurm_backend.submit_gpu_selfplay_job(board_type="hex8", num_players=3, num_games=7, **asked)
    return backend.submit_job.call_args.args[0].command


async def _by_scheduler(tmp_path, **asked):
    scheduler = unified_scheduler.UnifiedScheduler(db_path=str(tmp_path / "jobs.db"))
    scheduler._slurm_backend = MagicMock(submit_job=AsyncMock(return_value=1))
    with patch.object(unified_scheduler, "get_scheduler", return_value=scheduler):
        await unified_scheduler.submit_gpu_selfplay(board_type="hex8", num_players=3, num_games=7, **asked)
    return scheduler._slurm_backend.submit_job.call_args.args[0].command


@pytest.mark.asyncio
@pytest.mark.parametrize("submit", [_by_slurm, _by_scheduler])
@pytest.mark.parametrize(
    "asked, mode, evaluates",
    [
        ({}, "heuristic-only", True),
        ({"engine_mode": "heuristic"}, "heuristic-only", True),
        ({"engine_mode": "random"}, "random", False),
        ({"engine_mode": "random-only"}, "random", False),
    ],
)
async def test_games_are_near_random_only_if_the_job_asks_for_it(tmp_path, submit, asked, mode, evaluates):
    words = shlex.split(await submit(tmp_path, **asked))
    assert words[:2] == ["python3", "scripts/store_run_gpu_selfplay.py"]
    assert ("--use-heuristic" in words) is evaluates

    options, _ = create_argument_parser("test", include_gpu=True).parse_known_args(words[2:])
    assert (options.engine_mode, options.board, options.num_players, options.num_games) == (mode, "hex8", 3, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize("submit", [_by_slurm, _by_scheduler])
async def test_other_engine_modes_are_refused(tmp_path, submit):
    """The simulator would play its own moves under that name."""
    with pytest.raises(ValueError, match="gumbel-mcts"):
        await submit(tmp_path, engine_mode="gumbel-mcts")


@pytest.mark.asyncio
async def test_a_refused_job_is_not_recorded(tmp_path):
    scheduler = unified_scheduler.UnifiedScheduler(db_path=str(tmp_path / "jobs.db"))
    job = unified_scheduler.UnifiedJob(
        name="job", job_type=unified_scheduler.JobType.GPU_SELFPLAY, config={"engine_mode": "mcts"}
    )
    with patch.object(scheduler, "_record_job") as record, pytest.raises(ValueError):
        await scheduler.submit(job)
    record.assert_not_called()
