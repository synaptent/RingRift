"""An improvement loop whose round brought no games stops and says so.

Stand-ins only: no process, daemon or network is started, and no game is played.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from scripts.p2p.managers.job_manager import JobManager
from scripts.p2p.mixins.training_pipeline_mixin import TrainingPipelineMixin
from scripts.p2p.models import ImprovementLoopState


class Loop(TrainingPipelineMixin):
    def __init__(self, manager, state):
        self.job_manager = manager
        self.improvement_loop_state = {state.job_id: state}
        self._run_evaluation = AsyncMock()
        self._promote_model_if_better = AsyncMock()


@pytest.fixture
def loop(tmp_path):
    state = ImprovementLoopState(job_id="job", board_type="hex8", max_iterations=2, status="running")
    manager = JobManager(
        ringrift_path=str(tmp_path), node_id="node", peers={}, peers_lock=MagicMock(),
        active_jobs={}, jobs_lock=MagicMock(), improvement_loop_state={"job": state},
    )
    with (
        patch.object(manager, "_get_data_path", side_effect=lambda *parts: str(tmp_path.joinpath(*parts))),
        patch.object(manager, "_check_disk_space", return_value=(True, "")),
        patch.object(manager, "_emit_task_event"),
        patch.object(manager, "run_distributed_selfplay", AsyncMock()),
        patch.object(manager, "run_training", AsyncMock()),
    ):
        yield Loop(manager, state)


def _export(tmp_path, *, returncode: int, writes_file: bool):
    """The export program: it may write the training file that its command names."""

    async def start(*command, **_options):
        if writes_file:
            Path(command[command.index("--output") + 1]).touch()
        return MagicMock(pid=1, returncode=returncode, communicate=AsyncMock(return_value=(b"", b"")))

    for number in (1, 2):
        folder = tmp_path / "selfplay" / "improve_job" / f"iter_{number}"
        folder.mkdir(parents=True)
        (folder / "node_games.jsonl").touch()
    return patch("asyncio.create_subprocess_exec", side_effect=start)


def _assert_stopped(loop, reason):
    state = loop.improvement_loop_state["job"]
    assert (state.status, state.phase, state.current_iteration) == (f"error: {reason} in iteration 1", "export", 1)
    loop.job_manager.run_training.assert_not_called()
    loop._run_evaluation.assert_not_called()
    loop._promote_model_if_better.assert_not_called()


@pytest.mark.asyncio
async def test_a_round_without_games_stops_the_loop(loop):
    with patch("asyncio.create_subprocess_exec") as start:
        await loop._run_improvement_loop("job")
    start.assert_not_called()
    _assert_stopped(loop, "no games")


@pytest.mark.asyncio
@pytest.mark.parametrize("returncode, reason", [(0, "no games"), (1, "the export failed")])
async def test_an_export_without_a_file_stops_the_loop(loop, tmp_path, returncode, reason):
    with _export(tmp_path, returncode=returncode, writes_file=False):
        await loop._run_improvement_loop("job")
    _assert_stopped(loop, reason)


@pytest.mark.asyncio
async def test_a_loop_with_games_goes_on_to_the_end(loop, tmp_path):
    with _export(tmp_path, returncode=0, writes_file=True):
        await loop._run_improvement_loop("job")
    assert loop.improvement_loop_state["job"].status == "completed"
    assert loop.job_manager.run_training.call_count == 2
