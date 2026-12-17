"""The default (apply_move) minimax path counts depth in turns, not actions.

One RingRift turn is several actions (placement, movement, then line and
territory bookkeeping). The legacy path used up a depth unit on each of
them, so a depth-2 or depth-3 search never reached an opponent reply: it was
a one-turn greedy search.
"""

import random

from app.ai import minimax_ai
from app.ai.minimax_ai import MinimaxAI
from app.models import AIConfig, BoardType
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state


def _position_with_player_one_to_move():
    eng = DefaultRulesEngine()
    rng = random.Random(3)
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    plies = 0
    while True:
        moves = eng.get_valid_moves(st, st.current_player)
        if st.current_player == 1 and plies >= 4 and len(moves) > 3:
            return st
        st = eng.apply_move(st, rng.choice(moves))
        plies += 1


def test_depth_two_reaches_an_opponent_reply(monkeypatch):
    state = _position_with_player_one_to_move()
    ai = MinimaxAI(1, AIConfig(difficulty=4, think_time=600000, randomness=0.0, rngSeed=1, use_neural_net=False,
                                  use_incremental_search=False))
    ai.quiescence_enabled = False
    ai.max_branching_factor = 4
    ai._get_max_depth = lambda *_a, **_k: 2

    leaves: list[bool] = []
    path: list[int] = []
    orig = MinimaxAI._minimax

    def recording(self, gs, depth, *rest):
        path.append(gs.current_player)
        try:
            if depth == 0:
                leaves.append(any(p != self.player_number for p in path[:-1]))
            return orig(self, gs, depth, *rest)
        finally:
            path.pop()

    monkeypatch.setattr(MinimaxAI, "_minimax", recording)
    # Keep the tree small: three moves per node (the legacy path has no
    # branching cap of its own).
    full = ai.rules_engine.get_valid_moves
    monkeypatch.setattr(ai.rules_engine, "get_valid_moves", lambda *a, **k: full(*a, **k)[:3])
    assert ai.select_move(state) is not None
    assert leaves
    assert any(leaves), "no leaf of a depth-2 search came after an opponent action"


def test_a_seat_that_keeps_the_move_still_reaches_depth_zero():
    ai = MinimaxAI(1, AIConfig(difficulty=4, randomness=0.0, rngSeed=1, use_neural_net=False))
    depth, steps = 3, 0
    for _ in range(minimax_ai.MAX_SAME_TURN_STEPS):
        depth, steps = ai._legacy_next_depth(depth, 1, 1, steps)
    assert depth == 3
    depth, steps = ai._legacy_next_depth(depth, 1, 1, steps)
    assert (depth, steps) == (2, 0)
    assert ai._legacy_next_depth(2, 1, 2, 5) == (1, 0)
