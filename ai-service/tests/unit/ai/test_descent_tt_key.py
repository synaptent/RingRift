"""Descent's transposition-table key covers rings in hand.

The Zobrist hash leaves rings in hand out. Keyed on it alone, Descent reused
a stored child list from a position where the player still had rings; at
level 6 (hex8, real-rules search) it then tried to place a ring the player
no longer had and the service returned HTTP 500.
"""

from app.ai.descent_ai import DescentAI
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


def test_key_differs_when_only_rings_in_hand_differ():
    a = create_initial_state(BoardType.HEX8, 2)
    b = a.model_copy(deep=True)
    b.players[1].rings_in_hand = 0
    assert a.zobrist_hash == b.zobrist_hash  # the hash cannot tell them apart
    ai = DescentAI(1, AIConfig(difficulty=6, think_time=100, randomness=0.0, use_neural_net=False))
    assert ai._get_state_key(a) != ai._get_state_key(b)


def test_key_is_stable_for_equal_positions():
    a = create_initial_state(BoardType.HEX8, 2)
    ai = DescentAI(1, AIConfig(difficulty=6, think_time=100, randomness=0.0, use_neural_net=False))
    assert ai._get_state_key(a) == ai._get_state_key(a.model_copy(deep=True))
