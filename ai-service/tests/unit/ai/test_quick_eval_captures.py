"""The quick and the batch evaluation must see captures and penalties as the full rules do."""

from __future__ import annotations

import random

import pytest

from app.ai.batch_eval import (
    BoardArrays,
    batch_evaluate_positions,
    get_or_update_board_arrays,
    prepare_moves_for_batch,
)
from app.ai.heuristic_ai import HeuristicAI
from app.ai.lightweight_eval import evaluate_position_light, evaluate_stack_control_light
from app.ai.lightweight_state import LightweightStack, LightweightState
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus, Move, MoveType, Position
from app.training.initial_state import create_initial_state

CAPTURES = {MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT, MoveType.CHAIN_CAPTURE}
ZERO = {
    f"WEIGHT_{name}": 0.0
    for name in (
        "STACK_CONTROL", "NO_STACKS_PENALTY", "SINGLE_STACK_PENALTY", "TERRITORY", "RINGS_IN_HAND",
        "CENTER_CONTROL", "ELIMINATED_RINGS", "MARKER_COUNT", "VICTORY_PROXIMITY", "VICTORY_THRESHOLD_BONUS",
    )
}


def _ai() -> HeuristicAI:
    return HeuristicAI(1, AIConfig(difficulty=2, randomness=0.0, rng_seed=1))


def _snapshot(state: LightweightState):
    return (
        {key: (tuple(s.rings), s.controlling_player) for key, s in state.stacks.items()},
        {key: m.player for key, m in state.markers.items()},
    )


def _captures(board: BoardType, players: int, wanted: int = 60):
    """Captures from random games, with the position before and after by the full rules.

    Landing on a marker costs a ring, which neither evaluation looks at, so those are left out.
    """
    rng = random.Random(f"{board.value}:{players}")
    found = []
    for _ in range(60):
        state = create_initial_state(board, num_players=players)
        for _ in range(150):
            if state.game_status != GameStatus.ACTIVE or len(found) >= wanted:
                break
            moves = GameEngine.get_valid_moves(state, state.current_player)
            if not moves:
                needed = GameEngine.get_phase_requirement(state, state.current_player)
                move = GameEngine.synthesize_bookkeeping_move(needed, state) if needed else None
                if move is None:
                    break
                state = GameEngine.apply_move(state, move)
                continue
            for move in [m for m in moves if m.type in CAPTURES][:2]:
                if move.to.to_key() not in state.board.markers:
                    found.append((state, move, GameEngine.apply_move(state, move)))
            state = GameEngine.apply_move(state, rng.choice(moves))
        if len(found) >= wanted:
            break
    assert len(found) >= wanted, "the random games hold too few captures"
    return found


@pytest.mark.parametrize(("board", "players"), [
    (BoardType.SQUARE8, 2), (BoardType.HEX8, 2), (BoardType.SQUARE8, 3), (BoardType.HEX8, 4),
])
def test_a_capture_leaves_the_same_stacks_as_the_full_rules(board: BoardType, players: int) -> None:
    ai = _ai()
    seen_left = seen_gone = 0
    for state, move, after in _captures(board, players):
        light = LightweightState.from_game_state(state)
        before = _snapshot(light)
        undo = ai._make_move_light(light, move)
        real = {key: (tuple(s.rings), s.controlling_player) for key, s in after.board.stacks.items()}
        assert _snapshot(light)[0] == real
        light.unmake_move(undo)
        assert _snapshot(light) == before
        gone = move.capture_target.to_key() not in real
        seen_gone += gone
        seen_left += not gone
    assert seen_gone and seen_left


@pytest.mark.parametrize(("board", "players"), [
    (BoardType.SQUARE8, 2), (BoardType.HEX8, 2), (BoardType.SQUARE8, 3), (BoardType.HEX8, 4),
])
@pytest.mark.parametrize("name", [
    "STACK_CONTROL", "CENTER_CONTROL", "NO_STACKS_PENALTY", "SINGLE_STACK_PENALTY",
])
def test_the_batch_way_scores_a_capture_as_the_position_after_it(
    board: BoardType, players: int, name: str
) -> None:
    """Scoring a capture gives what doing nothing in the full rules' next position gives."""
    weights = {**ZERO, f"WEIGHT_{name}": 1.0}
    nothing = [("", "", 1, -1)]
    arrays = None  # kept from one position to the next, as HeuristicAI does
    for state, move, after in _captures(board, players):
        arrays = get_or_update_board_arrays(LightweightState.from_game_state(state), arrays)
        then = BoardArrays.from_lightweight_state(LightweightState.from_game_state(after))
        prepared = prepare_moves_for_batch([move], arrays.position_to_idx)
        for me in range(1, players + 1):
            got = batch_evaluate_positions(arrays, prepared, me, weights)[0]
            assert got == batch_evaluate_positions(then, nothing, me, weights)[0]


def _with_stacks(mine: int, theirs: int) -> LightweightState:
    state = LightweightState.from_game_state(create_initial_state(BoardType.SQUARE8, num_players=2))
    for player, row, count in ((1, 0, mine), (2, 7, theirs)):
        for x in range(count):
            state.stacks[f"{x},{row}"] = LightweightStack(f"{x},{row}", [player], player)
    return state


def test_few_stacks_cost_points_in_the_quick_way() -> None:
    def penalty(mine: int, theirs: int) -> float:
        return evaluate_stack_control_light(_with_stacks(mine, theirs), 1, 0.0, 50.0, 10.0, 0.0)

    assert [penalty(0, 3), penalty(1, 3), penalty(2, 3)] == [-50.0, -10.0, 0.0]
    assert [penalty(3, 0), penalty(3, 1), penalty(3, 2)] == [50.0, 10.0, 0.0]


def test_few_stacks_cost_points_in_the_batch_way() -> None:
    weights = {**ZERO, "WEIGHT_NO_STACKS_PENALTY": 50.0, "WEIGHT_SINGLE_STACK_PENALTY": 10.0}

    def penalty(mine: int) -> float:
        arrays = BoardArrays.from_lightweight_state(_with_stacks(mine, 3))
        return batch_evaluate_positions(arrays, [("", "", 1, -1)], 1, weights)[0]

    assert [penalty(0), penalty(1), penalty(2)] == [-50.0, -10.0, 0.0]


def test_the_built_in_penalties_have_the_sign_of_the_weight_sets() -> None:
    """Without weights, one stack must score like the class defaults (50 and 10), not the reverse."""
    state = _with_stacks(1, 3)
    named = {"WEIGHT_NO_STACKS_PENALTY": 50.0, "WEIGHT_SINGLE_STACK_PENALTY": 10.0}
    assert evaluate_position_light(state, 1, {}) == evaluate_position_light(state, 1, named)
    arrays = BoardArrays.from_lightweight_state(state)
    nothing = [("", "", 1, -1)]
    assert batch_evaluate_positions(arrays, nothing, 1, {})[0] == batch_evaluate_positions(arrays, nothing, 1, named)[0]


def test_a_capture_without_a_target_stack_is_refused_in_both_ways() -> None:
    state = _with_stacks(2, 2)
    move = Move(
        id="bad", type=MoveType.OVERTAKING_CAPTURE, player=1,
        from_pos=Position(x=0, y=0), to=Position(x=0, y=4),
    )
    with pytest.raises(ValueError, match="does not fit"):
        _ai()._make_move_light(state, move)
    arrays = BoardArrays.from_lightweight_state(state)
    with pytest.raises(ValueError, match="no target stack"):
        batch_evaluate_positions(arrays, prepare_moves_for_batch([move], arrays.position_to_idx), 1, {})
