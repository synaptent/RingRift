"""Saved hex maps may use axial keys. Legal replay moves still carry cube coordinates."""

import pytest

from app.core.zobrist import ZobristHash
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, MarkerInfo, Move, MoveType, Position, RingStack
from app.rules.capture_chain import (
    PyChainCaptureEnumerationOptions,
    PyChainCaptureStateSnapshot,
    enumerate_chain_capture_segments_py,
)
from app.training.initial_state import create_initial_state


def cube(x):
    return Position(x=x, y=0, z=-x)


def axial(x):
    return Position(x=x, y=0)


def stack(state, at, player, height=1):
    state.board.stacks[at.to_key()] = RingStack(
        position=at,
        rings=[player] * height,
        stackHeight=height,
        capHeight=height,
        controllingPlayer=player,
    )


@pytest.fixture(params=[BoardType.HEX8, BoardType.HEXAGONAL])
def state(request):
    game = create_initial_state(request.param)
    game.current_phase = GamePhase.MOVEMENT
    return game


def play(state, move):
    state.zobrist_hash = ZobristHash().compute_initial_hash(state)
    before = state.model_copy(deep=True)
    child = GameEngine.apply_move(state, move, trace_mode=True)
    assert state == before
    assert child.zobrist_hash == ZobristHash().compute_initial_hash(child)
    return child


def segment(capture):
    return Move(
        id="jump" if capture else "walk",
        type=MoveType.OVERTAKING_CAPTURE if capture else MoveType.MOVE_STACK,
        player=1,
        from_pos=cube(-3),
        capture_target=cube(0) if capture else None,
        to=cube(2),
        move_number=1,
    )


@pytest.mark.parametrize("capture", [False, True])
def test_replay_updates_the_stored_stacks_and_preserves_the_input(state, capture):
    stack(state, axial(-3), 1, 2)
    if capture:
        stack(state, axial(0), 2, 2)
    child = play(state, segment(capture))
    assert "-3,0" not in child.board.stacks
    assert child.board.stacks["2,0,-2"].rings == ([2, 1, 1] if capture else [1, 1])
    assert child.board.markers["-3,0,3"].player == 1
    assert len(child.board.stacks) == (2 if capture else 1)
    if capture:
        assert child.board.stacks["0,0"].rings == [2]
        assert "0,0,0" not in child.board.stacks


@pytest.mark.parametrize("capture", [False, True])
def test_passed_and_landing_markers_are_charged_once(state, capture):
    stack(state, cube(-3), 1, 2)
    if capture:
        stack(state, cube(0), 2)
    for x, owner in [(-2, 1), (1, 2), (2, 2)]:
        state.board.markers[axial(x).to_key()] = MarkerInfo(position=axial(x), player=owner, type="regular")
    child = play(state, segment(capture))
    assert child.board.collapsed_spaces == {"-2,0": 1}
    assert child.players[0].territory_spaces == 1
    assert child.board.markers["1,0"].player == 1
    assert "2,0" not in child.board.markers
    assert child.players[0].eliminated_rings == child.total_rings_eliminated == 1
    assert child.board.stacks["2,0,-2"].rings == ([2, 1] if capture else [1])


def test_cannot_offer_a_walk_onto_an_occupied_hex(state):
    stack(state, cube(-3), 1)
    stack(state, axial(-2), 2)
    moves = GameEngine.get_valid_moves(state, 1)
    assert any(m.type == MoveType.OVERTAKING_CAPTURE for m in moves)
    assert not any(m.type == MoveType.MOVE_STACK and m.to.y == 0 and m.to.x >= -2 for m in moves)
    with pytest.raises(ValueError, match="Invalid stack movement"):
        GameEngine.apply_move(state, segment(False), trace_mode=True)


@pytest.mark.parametrize("saved_key", ["-3,0", "-3,0,3"])
def test_enumerated_required_origins_are_canonical_and_playable(state, saved_key):
    stack(state, axial(-3), 1)
    stack(state, axial(-2), 2)
    stack(state, cube(3), 1)
    state.must_move_from_stack_key = saved_key
    moves = GameEngine.get_valid_moves(state, 1)
    for kind in [MoveType.MOVE_STACK, MoveType.OVERTAKING_CAPTURE]:
        choices = [m for m in moves if m.type == kind]
        assert choices
        assert all(m.from_pos == cube(-3) and m.to.z is not None for m in choices)
        child = play(state, choices[0])
        assert child.board.stacks[choices[0].to.to_key()].controlling_player == 1
        assert child.must_move_from_stack_key in (None, choices[0].to.to_key())
    with pytest.raises(ValueError, match="Invalid stack movement"):
        GameEngine.apply_move(state, segment(False).model_copy(update={"from_pos": cube(3), "to": cube(2)}))


def test_restore_a_mandatory_capture_from_an_axial_chain_position(state):
    stack(state, cube(-3), 1)
    stack(state, cube(-2), 2)
    stack(state, axial(0), 2)
    first = segment(True).model_copy(update={"capture_target": cube(-2), "to": cube(-1)})
    after = play(state, first)
    assert after.current_phase == GamePhase.CHAIN_CAPTURE
    after.chain_capture_state.current_position = axial(-1)
    moves = GameEngine.get_valid_moves(after, 1)
    follow = next(m for m in moves if m.type == MoveType.CONTINUE_CAPTURE_SEGMENT and m.to == cube(1))
    assert follow.from_pos == cube(-1)
    assert play(after, follow).board.stacks["1,0,-1"].rings == [2, 2, 1]


def test_capture_window_uses_only_the_previous_axial_landing(state):
    stack(state, cube(-3), 1)
    stack(state, axial(-2), 2)
    stack(state, cube(2), 1)
    state.current_phase = GamePhase.CAPTURE
    state.move_history = [segment(False).model_copy(update={"from_pos": cube(-4), "to": axial(-3)})]
    moves = GameEngine.get_valid_moves(state, 1)
    jumps = [m for m in moves if m.type == MoveType.OVERTAKING_CAPTURE]
    assert jumps and all(m.from_pos == cube(-3) for m in jumps)
    assert play(state, jumps[0]).board.stacks[jumps[0].to.to_key()].rings == [2, 1]


def test_a_landing_marker_can_hand_over_control_and_end_the_chain(state):
    stack(state, cube(-3), 1)
    stack(state, cube(0), 2)
    stack(state, cube(3), 2)
    state.board.markers["2,0"] = MarkerInfo(position=cube(2), player=2, type="regular")
    child = play(state, segment(True))
    assert child.board.stacks["2,0,-2"].rings == [2]
    assert child.current_phase != GamePhase.CHAIN_CAPTURE
    assert child.total_rings_eliminated == 1


def test_revisit_filter_is_opt_in_and_matches_an_axial_target(state):
    stack(state, cube(-3), 1)
    stack(state, cube(0), 2)
    snapshot = PyChainCaptureStateSnapshot(1, axial(-3), [axial(0)])
    assert enumerate_chain_capture_segments_py(state, snapshot)
    options = PyChainCaptureEnumerationOptions(disallow_revisited_targets=True)
    assert not enumerate_chain_capture_segments_py(state, snapshot, options)
