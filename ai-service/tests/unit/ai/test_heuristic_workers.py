"""A missing parallel result must never change the selected opponent."""

from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool

import pytest

from app.ai import heuristic_ai as mod
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


@pytest.fixture(autouse=True)
def reset_worker_health(monkeypatch):
    monkeypatch.setattr(mod, "_pool_broken", False, raising=False)



class _Executor:
    def __init__(self, failure):
        self.failure = failure

    def submit(self, fn, args):
        if self.failure == "submit":
            raise BrokenProcessPool()
        future = Future()
        if self.failure == "result":
            future.set_exception(BrokenProcessPool())
        elif self.failure == "missing":
            future.set_result([])
        else:
            future.set_result(fn(args))
        return future

    def shutdown(self, wait=False, **kwargs):
        pass


@pytest.mark.parametrize("failure", [None, "submit", "result", "missing"])
def test_parallel_path_preserves_the_selected_profile_and_scores_every_move(
    monkeypatch, failure
):
    state = create_initial_state(BoardType.HEX8, 2)
    player = mod.HeuristicAI(
        1,
        AIConfig(
            difficulty=3,
            heuristic_profile_id="custom",
            heuristic_eval_mode="light",
            rngSeed=23,
        ),
    )
    player.WEIGHT_STACK_CONTROL = 73.5
    moves = player.get_valid_moves(state)[:5]
    assert len(moves) == 5

    def score(self, child):
        assert self.config.heuristic_profile_id == "custom"
        assert self.eval_mode == "light"
        return self.WEIGHT_STACK_CONTROL + child.players[0].rings_in_hand

    monkeypatch.setattr(mod.HeuristicAI, "evaluate_position", score)
    monkeypatch.setattr(mod, "_parallel_executor", _Executor(failure))
    expected = [
        (m, 73.5 + state.players[0].rings_in_hand - m.placement_count) for m in moves
    ]
    assert player._evaluate_moves_parallel(state, moves) == expected
    if failure in {"submit", "result"}:
        assert mod._parallel_executor is None


@pytest.mark.parametrize(
    ("platform", "setting", "expected"),
    [
        ("darwin", None, False),
        ("darwin", "auto", False),
        ("darwin", "true", True),
        ("darwin", "off", False),
        ("linux", None, True),
        ("linux", "false", False),
    ],
)
def test_hex_process_policy(monkeypatch, platform, setting, expected):
    from types import SimpleNamespace

    state = create_initial_state(BoardType.HEX8, 2)
    player = mod.HeuristicAI(1, AIConfig(difficulty=2))
    monkeypatch.setattr(mod, "sys", SimpleNamespace(platform=platform), raising=False)
    if setting is None:
        monkeypatch.delenv("RINGRIFT_USE_PARALLEL_EVAL", raising=False)
    else:
        monkeypatch.setenv("RINGRIFT_USE_PARALLEL_EVAL", setting)
    assert player._should_use_parallel(state, 100) is expected
    assert not player._should_use_parallel(state, 1)


def test_native_failure_does_not_restart_a_crashing_pool_on_each_move(monkeypatch):
    state = create_initial_state(BoardType.HEX8, 2)
    player = mod.HeuristicAI(1, AIConfig(difficulty=2))
    monkeypatch.setenv("RINGRIFT_USE_PARALLEL_EVAL", "true")
    monkeypatch.setattr(mod, "_parallel_executor", _Executor("result"))
    assert player._should_use_parallel(state, 100)
    moves = player.get_valid_moves(state)[:2]
    assert len(player._evaluate_moves_parallel(state, moves)) == 2
    assert not player._should_use_parallel(state, 100)
