"""A hex stack's map key can be axial even when its position is a cube."""

import json
from pathlib import Path

import pytest

from app.core.zobrist import ZobristHash
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, Move, MoveType, Position, RingStack
from app.rules.mutable_state import MutableGameState
from app.rules.mutators.territory import TerritoryMutator
from app.rules.serialization import TestVector as Vector
from app.training.initial_state import create_initial_state

CUBE = Position(x=-1, y=2, z=-1)
KEY = "-1,2"


@pytest.fixture(params=[BoardType.HEX8, BoardType.HEXAGONAL])
def pending(request):
    state = create_initial_state(request.param)
    state.current_phase = GamePhase.LINE_PROCESSING
    state.pending_line_reward_elimination = True
    state.board.stacks[KEY] = RingStack(position=CUBE, rings=[2, 1, 1], stackHeight=3, capHeight=2, controllingPlayer=1)
    state.zobrist_hash = ZobristHash().compute_initial_hash(state)
    return state


@pytest.mark.parametrize("trace", [False, True])
def test_generated_line_payment(pending, trace):
    (move,) = GameEngine.get_valid_moves(pending, 1)
    assert move.to == CUBE and move.elimination_context == "line"
    before = pending.model_copy(deep=True)
    child = GameEngine.apply_move(pending, move, trace_mode=trace)
    assert child.players[0].eliminated_rings == child.total_rings_eliminated == 1
    assert child.board.stacks[KEY].rings == [2, 1]
    assert not child.pending_line_reward_elimination
    assert pending == before
    assert child.zobrist_hash == ZobristHash().compute_initial_hash(child)


@pytest.mark.parametrize("context", ["line", "territory", "forced", "recovery"])
@pytest.mark.parametrize("mutator", [False, True])
def test_stack_payment_preserves_key_and_hash(pending, context, mutator):
    player = 2 if context == "recovery" else 1
    move = Move(
        id=context,
        type=MoveType.FORCED_ELIMINATION if context == "forced" else MoveType.ELIMINATE_RINGS_FROM_STACK,
        player=player,
        to=CUBE,
        move_number=1,
        elimination_context=context,
    )
    if mutator:
        TerritoryMutator().apply(pending, move)
    else:
        GameEngine._apply_forced_elimination(pending, move)
    remaining = {"line": [2, 1], "recovery": [1, 1]}.get(context, [2])
    assert list(pending.board.stacks) == [KEY]
    assert pending.board.stacks[KEY].rings == remaining
    assert pending.board.stacks[KEY].controlling_player == remaining[-1]
    assert pending.players[player - 1].eliminated_rings == 3 - len(remaining)
    assert pending.zobrist_hash == ZobristHash().compute_initial_hash(pending)


def test_axial_line_payment_against_cube_key(pending):
    stack = pending.board.stacks.pop(KEY)
    stack.position = Position(x=-1, y=2)
    pending.board.stacks[CUBE.to_key()] = stack
    pending.zobrist_hash = ZobristHash().compute_initial_hash(pending)
    (move,) = GameEngine.get_valid_moves(pending, 1)
    result = GameEngine.apply_move(pending, move)
    assert result.board.stacks[CUBE.to_key()].rings == [2, 1]
    assert KEY not in result.board.stacks
    assert result.zobrist_hash == ZobristHash().compute_initial_hash(result)


@pytest.mark.parametrize("initial", [{}, {"1": 0}, {"1": 3}])
def test_search_can_pay_and_undo(pending, initial):
    pending.board.eliminated_rings = dict(initial)
    (move,) = GameEngine.get_valid_moves(pending, 1)
    search = MutableGameState.from_immutable(pending)
    before = search.zobrist_hash
    old_counts = dict(search.to_immutable().board.eliminated_rings)
    undo = search.make_move(move)
    paid = search.to_immutable()
    assert paid.board.stacks[KEY].rings == [2, 1]
    assert not paid.pending_line_reward_elimination
    assert paid.players[0].eliminated_rings == 1
    assert paid.board.eliminated_rings["1"] == initial.get("1", 0) + 1
    search.unmake_move(undo)
    assert search.zobrist_hash == before
    restored = search.to_immutable()
    assert restored.board.stacks[KEY].rings == [2, 1, 1]
    assert restored.pending_line_reward_elimination
    assert restored.board.eliminated_rings == old_counts


def test_generated_forced_payment():
    path = Path(__file__).resolve().parents[2] / "tests/fixtures/contract-vectors/v2/forced_elimination.vectors.json"
    vector = next(
        v for v in json.loads(path.read_text())["vectors"] if v["id"] == "forced_elimination.anm_guard.hexagonal"
    )
    state = Vector(vector).input_state
    state.board.stacks["0,0"] = state.board.stacks.pop("0,0,0")
    (move,) = GameEngine.get_valid_moves(state, 1)
    result = GameEngine.apply_move(state, move)
    assert result.players[0].eliminated_rings == 2
    assert result.current_player == 2
    assert "0,0" not in result.board.stacks and "0,0,0" not in result.board.stacks


@pytest.mark.parametrize("key", [KEY, CUBE.to_key()])
def test_search_recovery_extracts_only_the_buried_ring_and_undoes_it(pending, key):
    stack = pending.board.stacks.pop(KEY)
    stack.rings = [2, 1, 2, 1, 1]
    stack.stack_height = len(stack.rings)
    pending.board.stacks[key] = stack
    pending.current_phase = GamePhase.TERRITORY_PROCESSING
    pending.pending_line_reward_elimination = False
    pending.current_player = 2
    pending.zobrist_hash = ZobristHash().compute_initial_hash(pending)
    move = Move(
        id="recovery",
        type=MoveType.ELIMINATE_RINGS_FROM_STACK,
        player=2,
        to=CUBE,
        move_number=1,
        elimination_context="recovery",
    )
    search = MutableGameState.from_immutable(pending)
    undo = search.make_move(move)
    paid = search.to_immutable()
    assert paid.board.stacks[key].rings == [1, 2, 1, 1]
    assert paid.players[1].eliminated_rings == 1
    search.unmake_move(undo)
    assert search.to_immutable().board.stacks == pending.board.stacks


def test_illegal_recovery_does_not_corrupt_the_search_state(pending):
    pending.board.stacks[KEY].rings = [1, 1, 1]
    pending.board.stacks[KEY].cap_height = 3
    pending.current_player = 2
    pending.pending_line_reward_elimination = False
    pending.current_phase = GamePhase.TERRITORY_PROCESSING
    pending.zobrist_hash = ZobristHash().compute_initial_hash(pending)
    search = MutableGameState.from_immutable(pending)
    before = search.to_immutable()
    move = Move(
        id="invalid",
        type=MoveType.ELIMINATE_RINGS_FROM_STACK,
        player=2,
        to=CUBE,
        move_number=1,
        elimination_context="recovery",
    )
    with pytest.raises(ValueError, match="no buried ring"):
        search.make_move(move)
    assert search.zobrist_hash == before.zobrist_hash
    assert search.to_immutable() == before


def test_invalid_cube_cannot_claim_axial_stack(pending):
    (move,) = GameEngine.get_valid_moves(pending, 1)
    forged = move.model_copy(update={"to": Position(x=-1, y=2, z=0)})
    before = pending.model_copy(deep=True)
    with pytest.raises(ValueError):
        GameEngine.apply_move(pending, forged)
    with pytest.raises(ValueError):
        TerritoryMutator().apply(pending, forged)
    assert pending == before
