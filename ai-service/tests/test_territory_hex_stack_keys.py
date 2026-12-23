"""Hex boards may key a stack "x,y" or "x,y,z"; eliminating must find either.

_apply_territory_claim repeats the elimination until get_stack finds nothing, so
an elimination that misses the key get_stack found never returns.
"""

import pytest

from app.board_manager import BoardManager
from app.game_engine import GameEngine
from app.models import BoardType, Position, RingStack
from app.rules.mutators.territory import TerritoryMutator
from tests.rules.test_recovery import create_test_state


@pytest.mark.parametrize("eliminate", [
    GameEngine._eliminate_top_ring_at,
    TerritoryMutator()._eliminate_top_ring_at,
], ids=["game_engine", "mutator"])
@pytest.mark.parametrize(("key", "position"), [
    ("1,-1", Position(x=1, y=-1, z=0)),
    ("1,-1,0", Position(x=1, y=-1)),
    ("1,-1,0", Position(x=1, y=-1, z=0)),
])
def test_elimination_finds_the_stack_get_stack_finds(eliminate, key, position) -> None:
    state = create_test_state(board_type=BoardType.HEX8)
    state.board.stacks[key] = RingStack(
        position=position, rings=[1, 2], controlling_player=2, stack_height=2, cap_height=1
    )

    eliminate(state, position, credited_player=1)
    assert list(state.board.stacks) == [key]
    assert state.board.stacks[key].rings == [1]

    eliminate(state, position, credited_player=1)
    assert BoardManager.get_stack(position, state.board) is None
    assert state.total_rings_eliminated == 2
