"""A phase-appropriate capture can still be illegal under R101 and R103."""

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, Move, MoveType, Position, RingStack
from app.rules.validators.capture import CaptureValidator
from app.training.initial_state import create_initial_state


@pytest.fixture(
    params=[BoardType.HEX8, BoardType.HEXAGONAL, BoardType.SQUARE8, BoardType.SQUARE19]
)
def jump(request):
    state = create_initial_state(request.param)
    state.current_phase = GamePhase.MOVEMENT

    def pos(x, y=0):
        return Position(
            x=x, y=y, z=-x - y if state.board.type.value.startswith("hex") else None
        )

    def add(at, player, height=1):
        state.board.stacks[at.to_key()] = RingStack(
            position=at,
            rings=[player] * height,
            stackHeight=height,
            capHeight=height,
            controllingPlayer=player,
        )

    add(pos(0), 1, 3)
    add(pos(1), 2)
    move = Move(
        id="jump",
        type=MoveType.OVERTAKING_CAPTURE,
        player=1,
        from_pos=pos(0),
        capture_target=pos(1),
        to=pos(3),
        move_number=1,
    )
    return state, move, pos, add


def test_legal_segment_at_minimum_distance(jump):
    state, move, pos, _ = jump
    assert CaptureValidator().validate(state, move)
    child = GameEngine.apply_move(state, move)
    assert child.board.stacks[pos(3).to_key()].stack_height == 4
    assert pos(1).to_key() not in child.board.stacks


@pytest.mark.parametrize(
    "kind",
    [
        "short",
        "bent",
        "blocked",
        "occupied",
        "cap",
        "placement",
        "post-move",
        "continuation",
    ],
)
def test_illegal_segment_rejected_before_mutation(jump, kind):
    state, move, pos, add = jump
    other = pos(0, 2)
    if kind == "short":
        move = move.model_copy(update={"to": pos(2)})
    elif kind == "bent":
        move = move.model_copy(
            update={"to": pos(3, -1 if state.board.type.value.startswith("hex") else 1)}
        )
    elif kind == "blocked":
        state.board.collapsed_spaces[pos(2).to_key()] = 2
    elif kind == "occupied":
        add(pos(3), 1)
    elif kind == "cap":
        add(pos(1), 2, 4)
    elif kind == "placement":
        add(other, 1)
        state.must_move_from_stack_key = other.to_key()
    elif kind == "post-move":
        add(other, 1)
        state.current_phase = GamePhase.CAPTURE
        state.move_history = [
            Move(
                id="previous",
                type=MoveType.MOVE_STACK,
                player=1,
                from_pos=pos(0, 3),
                to=other,
            )
        ]
    elif kind == "continuation":
        add(other, 1)
        state.current_phase = GamePhase.CHAIN_CAPTURE
        move = move.model_copy(update={"type": MoveType.CONTINUE_CAPTURE_SEGMENT})
        state.move_history = [
            Move(
                id="previous",
                type=MoveType.OVERTAKING_CAPTURE,
                player=1,
                from_pos=pos(0, 4),
                capture_target=pos(0, 3),
                to=other,
            )
        ]
    before = state.model_dump()
    for trace in (False, True):
        with pytest.raises(ValueError, match=r"(?i)capture"):
            GameEngine.apply_move(state, move, trace_mode=trace)
    assert not CaptureValidator().validate(state, move)
    assert state.model_dump() == before


@pytest.mark.parametrize("phase", [GamePhase.CAPTURE, GamePhase.CHAIN_CAPTURE])
def test_cannot_choose_a_new_attacker_without_a_prior_landing(jump, phase):
    state, move, _, _ = jump
    state.current_phase = phase
    if phase == GamePhase.CHAIN_CAPTURE:
        move = move.model_copy(update={"type": MoveType.CONTINUE_CAPTURE_SEGMENT})
    with pytest.raises(ValueError, match=r"(?i)capture"):
        GameEngine.apply_move(state, move)
