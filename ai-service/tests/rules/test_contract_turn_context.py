"""Decision constraints must survive a contract snapshot before replay."""

import json

import pytest

from app.game_engine import GameEngine
from app.models import (
    BoardType, ChainCaptureState, GamePhase, MoveType, Position, RingStack,
)
from app.rules.serialization import deserialize_game_state, serialize_game_state
from app.training.initial_state import create_initial_state


def _two_stacks():
    state = create_initial_state(BoardType.SQUARE8)
    for x in (1, 5):
        pos = Position(x=x, y=2)
        state.board.stacks[pos.to_key()] = RingStack(
            position=pos, rings=[1, 1], stackHeight=2, capHeight=2, controllingPlayer=1,
        )
    return state


def _roundtrip(state):
    return deserialize_game_state(json.loads(json.dumps(serialize_game_state(state))))


def test_only_the_required_stack_can_move_after_contract_restore():
    state = _two_stacks()
    state.current_phase = GamePhase.MOVEMENT
    state.must_move_from_stack_key = "1,2"
    restored = _roundtrip(state)
    moves = GameEngine.get_valid_moves(restored, 1)
    assert {m.from_pos.to_key() for m in moves} == {"1,2"}


def test_pending_line_still_requires_a_payment_after_contract_restore():
    state = _two_stacks()
    state.current_phase = GamePhase.LINE_PROCESSING
    state.pending_line_reward_elimination = True
    restored = _roundtrip(state)
    choices = GameEngine.get_valid_moves(restored, 1)
    assert {(m.type, m.to.to_key(), m.elimination_context) for m in choices} == {
        (MoveType.ELIMINATE_RINGS_FROM_STACK, "1,2", "line"),
        (MoveType.ELIMINATE_RINGS_FROM_STACK, "5,2", "line"),
    }


def test_chain_start_and_current_origin_survive_a_snapshot():
    state = _two_stacks()
    state.current_phase = GamePhase.CHAIN_CAPTURE
    at = Position(x=5, y=2)
    state.chain_capture_state = ChainCaptureState(
        playerNumber=1, startPosition=Position(x=3, y=2), currentPosition=at,
        segments=[], availableMoves=[], visitedPositions=["3,2", "5,2"],
    )
    payload = json.loads(json.dumps(serialize_game_state(state)))
    assert payload["chainCapturePosition"] == {"x": 5, "y": 2}
    assert deserialize_game_state(payload).chain_capture_state == state.chain_capture_state
    full = payload.pop("chainCaptureState")
    assert deserialize_game_state(payload).chain_capture_state.current_position == at
    payload["chainCaptureState"] = full
    payload["chainCapturePosition"]["x"] = 1
    with pytest.raises(ValueError, match="chainCapturePosition"):
        deserialize_game_state(payload)


def test_lps_actor_mask_and_streak_are_not_reset_at_restore():
    state = _two_stacks()
    state.lps_round_index = 7
    state.lps_current_round_first_player = 2
    state.lps_current_round_actor_mask = {1: True, 2: False}
    state.lps_exclusive_player_for_completed_round = 1
    state.lps_consecutive_exclusive_player = 1
    state.lps_consecutive_exclusive_rounds = 2
    restored = _roundtrip(state)
    for field in type(state).model_fields:
        if field.startswith("lps_"):
            assert getattr(restored, field) == getattr(state, field), field
