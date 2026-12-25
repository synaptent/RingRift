"""Which networks the stale evaluation daemon asks to evaluate again."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.coordination.stale_evaluation_daemon import (
    StaleEvaluationConfig,
    StaleEvaluationDaemon,
    StaleModelInfo,
)


@pytest.fixture
def run_cycle(tmp_path):
    """Run one cycle with these names, oldest rating first, and return what was requested."""

    async def run(names, *, without_file=(), refused=(), same_file=()):
        ratings = []
        for age, name in enumerate(reversed(names), start=2):
            path = tmp_path / ("shared.pth" if name in same_file else f"{name}.pth")
            if name not in without_file:
                path.touch()
            ratings.insert(0, StaleModelInfo(name, str(path), "hex8", 2, 1500.0, 50, 0.0, float(age)))

        daemon = StaleEvaluationDaemon(StaleEvaluationConfig(max_models_per_cycle=2))
        daemon._find_stale_ratings = AsyncMock(return_value=ratings)
        daemon._emit_evaluation_requested = AsyncMock()
        daemon._eval_queue = MagicMock()
        daemon._eval_queue.add_request.side_effect = lambda model_path, **_: (
            None if model_path in [str(tmp_path / f"{name}.pth") for name in refused] else model_path
        )
        await daemon._run_cycle()
        requested = [call.args[0].participant_id for call in daemon._emit_evaluation_requested.await_args_list]
        assert daemon._stats.models_queued == len(requested)
        return requested

    return run


@pytest.mark.asyncio
async def test_at_most_the_allowed_number_is_requested(run_cycle):
    assert await run_cycle(["a", "b", "c"]) == ["a", "b"]


@pytest.mark.asyncio
async def test_names_without_a_file_take_no_place(run_cycle):
    names = ["gone1", "gone2", "gone3", "a", "b", "c"]
    assert await run_cycle(names, without_file=names[:3]) == ["a", "b"]


@pytest.mark.asyncio
async def test_old_entries_of_games_against_itself_take_no_place(run_cycle):
    names = [f"canonical_hex8_2p:gumbel_mcts:d{depth}:p{seat}" for depth in (2, 4) for seat in (0, 1)]
    assert await run_cycle([*names, "a", "b"]) == ["a", "b"]


@pytest.mark.asyncio
async def test_a_request_the_queue_refuses_takes_no_place(run_cycle):
    assert await run_cycle(["failed", "a", "b"], refused=["failed"]) == ["a", "b"]


@pytest.mark.asyncio
async def test_names_with_the_same_file_take_one_place(run_cycle):
    names = ["shared:d2", "shared:d4", "shared:d6"]
    assert await run_cycle([*names, "a", "b"], same_file=names) == ["shared:d2", "a"]


@pytest.mark.asyncio
async def test_nothing_is_requested_if_no_name_has_a_file(run_cycle):
    assert await run_cycle(["gone1", "gone2"], without_file=["gone1", "gone2"]) == []
