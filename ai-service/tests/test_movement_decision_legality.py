"""R090-092. The phase alone cannot establish whether a stack can move."""

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, MarkerInfo, Move, MoveType, Position, RingStack
from app.training.initial_state import create_initial_state


@pytest.fixture(params=[BoardType.SQUARE8, BoardType.HEX8, BoardType.SQUARE19, BoardType.HEXAGONAL])
def walk(request):
    state = create_initial_state(request.param)
    state.current_phase = GamePhase.MOVEMENT
    hex_board = state.board.type.value.startswith("hex")

    def pos(x, y=0):
        return Position(x=x, y=y, z=-x-y if hex_board else None)

    for at, player, height in [(pos(0), 1, 2), (pos(1), 2, 1), (pos(0, 3), 1, 1)]:
        state.board.stacks[at.to_key()] = RingStack(
            position=at, rings=[player]*height, stackHeight=height,
            capHeight=height, controllingPlayer=player,
        )
    state.board.collapsed_spaces[pos(0, 1).to_key()] = 1
    move = Move(
        id="walk", type=MoveType.MOVE_STACK, player=1,
        from_pos=pos(0), to=pos(2, -2 if hex_board else 2), move_number=1,
    )
    return state, move, pos, hex_board


def test_marker_crossing_and_landing(walk):
    state, move, pos, hex_board = walk
    for at, p in ((pos(1, -1 if hex_board else 1), 2), (move.to, 1)):
        state.board.markers[at.to_key()] = MarkerInfo(position=at, player=p, type="regular")
    result = GameEngine.apply_move(state, move)
    assert result.board.stacks[move.to.to_key()].stack_height == 1
    assert result.players[0].eliminated_rings == 1
    assert move.to.to_key() not in result.board.markers


@pytest.mark.parametrize("kind", [
    "short", "blocked", "collapsed", "occupied", "same", "bent", "off",
    "other", "wrong_stack", "noop", "alias",
])
def test_invalid_movement(walk, kind):
    state, move, pos, hex_board = walk
    if kind == "wrong_stack":
        state.must_move_from_stack_key = pos(0, 3).to_key()
    elif kind == "other":
        move = move.model_copy(update={"from_pos": pos(1), "to": pos(2)})
    elif kind == "noop":
        move = move.model_copy(update={
            "type": MoveType.NO_MOVEMENT_ACTION, "from_pos": None, "to": pos(0),
        })
    else:
        target = {
            "short": pos(1, -1 if hex_board else 1),
            "blocked": pos(2), "collapsed": pos(0, 2), "occupied": pos(0, 3),
            "same": pos(0), "bent": pos(2, 1), "off": pos(20),
            "alias": Position(x=2, y=-2) if hex_board else Position(x=2, y=2, z=0),
        }[kind]
        move = move.model_copy(update={"to": target})
    before = state.model_dump()
    for trace in (False, True):
        with pytest.raises(ValueError, match="(?i)movement"):
            GameEngine.apply_move(state, move, trace_mode=trace)
    assert state.model_dump() == before
