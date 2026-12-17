"""Descent loads its network before the move clock starts.

A slow first network call (lazy model load) used to eat the whole think
time, so the root was never expanded and the move was a random fallback.
"""

import time

import pytest

from app.ai.descent_ai import DescentAI
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


class _SlowFirstNet:
    def __init__(self):
        self.calls = 0

    def evaluate_batch(self, states, **_kw):
        self.calls += 1
        if self.calls == 1:
            time.sleep(0.6)  # model load
        return [0.0] * len(states), None


@pytest.mark.parametrize("incremental", [True, False])
def test_first_move_is_searched_not_random(incremental):
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    ai = DescentAI(
        1,
        AIConfig(
            difficulty=5,
            randomness=0.0,
            think_time=300,
            rngSeed=1,
            use_incremental_search=incremental,
        ),
    )
    ai.neural_net = _SlowFirstNet()
    ai.hex_encoder = None
    ai.nn_batcher = None

    def _no_random(_items):
        raise AssertionError("fell back to a random move")

    ai.get_random_element = _no_random
    assert ai.select_move(state) is not None
    assert ai.neural_net.calls > 1
