"""Jobs that a node starts for itself: their label and their id.

Stand-ins only: no process, daemon or network is started, and no game is played.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.training.selfplay_config import create_argument_parser
from scripts.p2p.orchestrators.process_spawner_orchestrator import ProcessSpawnerOrchestrator


@pytest.fixture
def spawner(tmp_path):
    p2p = MagicMock(ringrift_path=str(tmp_path), node_id="node", local_jobs={}, job_coordination_manager=None)
    spawner = ProcessSpawnerOrchestrator(p2p)
    with (
        patch.object(spawner, "_local_selfplay_allowed", return_value=True),
        patch.object(spawner, "_get_ai_service_path", return_value=str(tmp_path)),
        patch("scripts.p2p.orchestrators.process_spawner_orchestrator.HAS_SAFEGUARDS", False),
    ):
        yield spawner


@pytest.mark.asyncio
async def test_a_graphics_card_job_is_labelled_with_the_mode_it_is_given(spawner):
    with patch.object(spawner, "_spawn_selfplay_job", return_value=(SimpleNamespace(), MagicMock())) as start:
        assert await spawner._start_gpu_selfplay_job("job", "gpu_selfplay", "hex8", 2, "0")
    label = start.call_args.kwargs["engine_mode"]
    options = start.call_args.kwargs["cmd"][2:]
    parser = create_argument_parser(include_gpu=True)
    assert parser.parse_args(options).engine_mode == label == parser.get_default("engine_mode")
    (tracked,) = spawner._p2p.selfplay_scheduler.track_diversity.call_args.args
    assert tracked["engine_mode"] == label


@pytest.mark.asyncio
@pytest.mark.parametrize("job_id, starts", [
    ("selfplay-node.1-1766000000_gpu0", True),
    ("a/b", False), ("..", False), (".hidden", False), ("a b", False), ("a\n", False),
])
async def test_a_job_id_must_be_usable_as_a_folder_name(spawner, job_id, starts):
    with patch.object(spawner, "_start_gpu_selfplay_job", AsyncMock(return_value="job")) as start:
        job = await spawner.start_local_job("gpu_selfplay", board_type="hex8", job_id=job_id)
    assert (job == "job") is start.called is starts
