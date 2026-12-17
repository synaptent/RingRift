"""Minimax stops when its time budget runs out.

The clock was checked every 100 nodes and only that node returned early;
the rest of the subtree kept searching, so a level-4 move took ~5 s on a
3.2 s budget. A depth cut short is also no longer used past depth 1.
"""

import random
import time

from app.ai.minimax_ai import MinimaxAI
from app.models import AIConfig, BoardType
from app.training.env import RingRiftEnv


def _midgame_state():
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=3)
    s = env.reset(seed=3)
    rng = random.Random(3)
    for _ in range(12):
        s, *_ = env.step(rng.choice(env.legal_moves()))
    return s


def _slow_ai(state, think_ms):
    ai = MinimaxAI(state.current_player, AIConfig(difficulty=4, think_time=think_ms, randomness=0.0, rngSeed=1, use_neural_net=False))

    def slow_eval(*_a, **_k):
        time.sleep(0.002)
        return 0.0

    ai._evaluate_mutable = slow_eval
    ai.evaluate_position = slow_eval
    return ai


def test_move_returns_close_to_budget():
    state = _midgame_state()
    ai = _slow_ai(state, 200)
    t = time.time()
    move = ai.select_move(state)
    elapsed = time.time() - t
    assert move is not None
    # Up to 100 nodes (~0.2 s here) may run before the clock is checked.
    assert elapsed < 0.2 + 0.35, elapsed


def test_timeout_does_not_carry_into_the_next_move():
    state = _midgame_state()
    ai = _slow_ai(state, 50)
    ai.select_move(state)
    # Whether that tiny search overran is down to timing noise; what matters
    # is that a timed-out move does not poison the next one.
    ai._search_aborted = True
    # Same AI, real evaluator, a one-turn search with a generous budget: it
    # must run to completion rather than unwind at the first node. (Depth
    # counts turns, so depth 2 would search the opponent's whole turn too.)
    del ai._evaluate_mutable, ai.evaluate_position
    ai.config = AIConfig(difficulty=2, think_time=120000, randomness=0.0, rngSeed=1, use_neural_net=False)
    ai._get_max_depth = lambda *_a, **_k: 1
    ai.select_move(state)
    assert not ai._search_aborted
    assert ai.nodes_visited > 1
