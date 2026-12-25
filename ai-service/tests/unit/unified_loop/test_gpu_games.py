"""The unified loop's GPU games: never nearly random, and never announced, because nothing stores them."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ai.gpu_parallel_games import ParallelGameRunner
from scripts.unified_loop import selfplay


@pytest.fixture
def play(tmp_path, monkeypatch):
    """Ask for four games in batches of two. Returns the answer, the batches' options and the event bus."""
    monkeypatch.setattr(selfplay, "AI_SERVICE_ROOT", tmp_path)  # Without any network
    monkeypatch.setattr(selfplay, "DISABLE_LOCAL_TASKS", False)
    bus = MagicMock(publish=AsyncMock())
    generator = selfplay.LocalSelfplayGenerator(MagicMock(), bus)
    monkeypatch.setattr(generator, "_has_gpu_selfplay", lambda: True)
    batches = []

    def start(failure=None, **options):
        def run_games(runner, **kwargs):
            batches.append(kwargs)
            runner.policy_failure = failure

        monkeypatch.setattr(ParallelGameRunner, "run_games", run_games)
        answer = asyncio.run(generator.generate_games_gpu(4, "square8_2p", batch_size=2, **options))
        return answer, batches, bus
    return start


def test_nearly_random_games_are_not_started(play):
    answer, batches, bus = play()
    assert (answer["success"], answer["games"], batches) == (False, 0, [])
    assert "nearly random" in answer["error"]
    bus.publish.assert_not_called()


def test_games_that_are_not_stored_are_not_announced(play):
    answer, batches, bus = play(per_player_personas=["aggressive", "defensive"])
    assert (answer["success"], answer["games"]) == (True, 4)
    assert batches == [{"emit_events": False}] * 2
    bus.publish.assert_not_called()


def test_a_failed_network_ends_the_games_after_its_batch(play):
    answer, batches, _ = play(failure="RuntimeError: no memory", per_player_personas=["aggressive", "defensive"])
    assert (answer["success"], answer["games"], len(batches)) == (False, 0, 1)
    assert "no memory" in answer["error"]
