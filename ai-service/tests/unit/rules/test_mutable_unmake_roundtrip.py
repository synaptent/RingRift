"""make_move followed by unmake_move must give back the exact original state.

MutableGameState make/unmake is the default search path for levels 4-7.
Unmake used to restore its records dict by dict in a fixed order; when a
move landed on an empty cell and then lost its top ring (landing on a
marker), the landing cell came back as a phantom stack while the hash was
restored to the old value, corrupting every sibling line of the search.
"""

import random

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def _key(state):
    board = state.board
    return (
        state.current_player,
        state.current_phase.value,
        state.game_status.value,
        state.winner,
        tuple(sorted((k, tuple(v.rings)) for k, v in board.stacks.items())),
        tuple(sorted((k, v.player) for k, v in board.markers.items())),
        tuple(sorted(board.collapsed_spaces.items())),
        tuple((p.rings_in_hand, p.eliminated_rings, p.territory_spaces) for p in state.players),
    )


@pytest.mark.parametrize(
    "board_type,num_players,seed",
    [
        (BoardType.SQUARE8, 2, 7),
        (BoardType.SQUARE8, 2, 8),
        (BoardType.SQUARE8, 3, 9),
        (BoardType.HEX8, 2, 10),
        (BoardType.HEX8, 4, 11),
    ],
)
def test_make_then_unmake_restores_state(board_type, num_players, seed):
    rng = random.Random(seed)
    state = create_initial_state(board_type=board_type, num_players=num_players)
    failures = []
    for _ in range(300):
        if state.game_status != GameStatus.ACTIVE:
            break
        player = state.current_player
        moves = GameEngine.get_valid_moves(state, player)
        move = (
            rng.choice(moves)
            if moves
            else GameEngine.synthesize_bookkeeping_move(
                GameEngine.get_phase_requirement(state, player), state
            )
        )
        mutable = MutableGameState.from_immutable(state)
        before, hash_before = _key(mutable.to_immutable()), mutable.zobrist_hash
        undo = mutable.make_move(move)
        mutable.unmake_move(undo)
        if _key(mutable.to_immutable()) != before or mutable.zobrist_hash != hash_before:
            failures.append(move.type.value)
        state = GameEngine.apply_move(state, move)
    assert failures == []
