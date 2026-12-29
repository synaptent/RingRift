"""R075 (user decision 21 Dec 2026, Mission 1222 brief 051).

A recovery-eligible player with no legal recovery slide records
no_movement_action. skip_recovery declines a choice, so it needs at least one
slide. Old records that used skip_recovery in the no-slide spot still replay
under recorded_replay.
"""

import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from datetime import datetime

from app.game_engine import GameEngine
from app.game_engine.phase_requirements import PhaseRequirementType
from app.models import GamePhase, Move, MoveType, Position
from app.rules import global_actions as ga
from app.rules.default_engine import DefaultRulesEngine
from app.rules.fsm import validate_move_for_phase
from app.rules.legacy import replay_with_legacy_fallback
from tests.rules.test_placement_helpers import _b050_blocked_recovery, _b050_position, _b050_stack


def _movement(free):
    """P1: no stacks, one marker at (0,0), one ring buried under P2 at (7,7)."""
    state = _b050_position([_b050_stack(7, 7, [2, 1])], [(0, 0, 1)], free)
    return state.model_copy(update={"current_phase": GamePhase.MOVEMENT})


def _no_slide():
    # (0,0) is walled in by collapsed cells: the marker cannot slide anywhere.
    return _movement([(0, 0), (7, 7)])


def _slide():
    # (0,1) is empty: a fallback slide exists.
    return _movement([(0, 0), (0, 1), (7, 7)])


def _move(move_type, number=1):
    return Move(
        id=f"b051-{move_type.value}",
        type=move_type,
        player=1,
        to=Position(x=0, y=0),
        timestamp=datetime(2026, 1, 1),
        thinkTime=0,
        moveNumber=number,
    )


def _types(state):
    return [m.type for m in GameEngine.get_valid_moves(state, 1)]


def test_no_slide_offers_nothing_and_requires_no_movement_action() -> None:
    state = _no_slide()

    # HEAD offered [skip_recovery] here.
    assert _types(state) == []
    requirement = GameEngine.get_phase_requirement(state, 1)
    assert requirement is not None
    assert requirement.type == PhaseRequirementType.NO_MOVEMENT_ACTION_REQUIRED


def test_no_slide_rules_engine_refuses_skip_and_accepts_no_movement_action() -> None:
    state = _no_slide()
    engine = DefaultRulesEngine()

    assert engine.validate_move(state, _move(MoveType.SKIP_RECOVERY)) is False
    assert engine.validate_move(state, _move(MoveType.NO_MOVEMENT_ACTION)) is True


def test_no_slide_both_python_validators_agree() -> None:
    """The rules engine and the FSM validator must give the same answers."""
    for state in (_no_slide(), _slide()):
        engine = DefaultRulesEngine()
        for move_type in (MoveType.SKIP_RECOVERY, MoveType.NO_MOVEMENT_ACTION):
            move = _move(move_type)
            assert validate_move_for_phase(state.current_phase, move, state).ok == engine.validate_move(
                state, move
            ), (move_type, len(_types(state)))


def test_no_slide_live_apply_refuses_skip_and_trace_mode_alone_does_too() -> None:
    state = _no_slide()
    skip = _move(MoveType.SKIP_RECOVERY)

    with pytest.raises(ValueError):
        GameEngine.apply_move(state, skip)
    # trace_mode alone is also used by live AI loops, so it must not accept it.
    with pytest.raises(ValueError):
        GameEngine.apply_move(state, skip, trace_mode=True)


def test_no_slide_no_movement_action_reaches_line_processing_for_same_player() -> None:
    state = _no_slide()
    after = GameEngine.apply_move(state, _move(MoveType.NO_MOVEMENT_ACTION))

    assert after.current_phase == GamePhase.LINE_PROCESSING
    assert after.current_player == 1


def test_old_no_slide_skip_record_replays_like_no_movement_action() -> None:
    state = _no_slide()

    skip = _move(MoveType.SKIP_RECOVERY)
    legacy = GameEngine.apply_move(state, skip, trace_mode=True, recorded_replay=True)
    result = replay_with_legacy_fallback({"initial_state": state, "moves": [skip.model_dump(mode="json")]}, strict=True)
    assert result.final_state is not None
    assert result.final_state.current_phase == legacy.current_phase
    assert result.final_state.zobrist_hash == legacy.zobrist_hash
    canonical = GameEngine.apply_move(state, _move(MoveType.NO_MOVEMENT_ACTION))

    assert legacy.current_phase == canonical.current_phase == GamePhase.LINE_PROCESSING
    assert legacy.current_player == canonical.current_player
    assert legacy.board.stacks.keys() == canonical.board.stacks.keys()
    assert legacy.board.markers.keys() == canonical.board.markers.keys()
    assert [p.rings_in_hand for p in legacy.players] == [p.rings_in_hand for p in canonical.players]
    assert legacy.zobrist_hash == canonical.zobrist_hash


def test_legacy_reader_replays_both_blocked_skips_in_sequence() -> None:
    state = _b050_blocked_recovery()
    old = [_move(MoveType.SKIP_PLACEMENT), _move(MoveType.SKIP_RECOVERY, 2)]
    expected = GameEngine.apply_move(state, _move(MoveType.NO_PLACEMENT_ACTION))
    expected = GameEngine.apply_move(expected, _move(MoveType.NO_MOVEMENT_ACTION, 2))
    result = replay_with_legacy_fallback({"initial_state": state, "moves": iter(old)}, strict=True)
    assert result.final_state is not None
    assert result.final_state.current_phase == expected.current_phase == GamePhase.LINE_PROCESSING
    assert result.final_state.current_player == expected.current_player
    assert result.final_state.board == expected.board
    assert result.final_state.zobrist_hash == expected.zobrist_hash


def test_no_slide_player_is_still_anm() -> None:
    state = _no_slide()

    assert ga.has_phase_local_interactive_move(state, 1) is False
    assert ga.is_anm_state(state) is True


def test_slide_exists_keeps_slides_and_skip_and_refuses_no_movement_action() -> None:
    state = _slide()
    types = _types(state)
    engine = DefaultRulesEngine()

    assert MoveType.RECOVERY_SLIDE in types
    assert types.count(MoveType.SKIP_RECOVERY) == 1
    assert GameEngine.get_phase_requirement(state, 1) is None
    assert engine.validate_move(state, _move(MoveType.SKIP_RECOVERY)) is True
    assert engine.validate_move(state, _move(MoveType.NO_MOVEMENT_ACTION)) is False
    assert validate_move_for_phase(state.current_phase, _move(MoveType.SKIP_RECOVERY), state).ok is True
    assert validate_move_for_phase(state.current_phase, _move(MoveType.NO_MOVEMENT_ACTION), state).ok is False
    # Live apply of the skip still works when a slide exists.
    after = GameEngine.apply_move(state, _move(MoveType.SKIP_RECOVERY))
    assert after.current_phase == GamePhase.LINE_PROCESSING
    assert ga.is_anm_state(state) is False


def test_recorded_replay_refuses_skip_for_a_player_who_is_not_eligible() -> None:
    """Only an eligible no-slide skip is a legacy record; anything else stays refused."""
    state = _b050_position([_b050_stack(7, 7, [2])], [], [(0, 0), (7, 7)])
    state = state.model_copy(update={"current_phase": GamePhase.MOVEMENT})

    skip = _move(MoveType.SKIP_RECOVERY)
    with pytest.raises(ValueError):
        GameEngine.apply_move(state, skip, trace_mode=True, recorded_replay=True)
    with pytest.raises(ValueError, match="Cannot skip recovery"):
        replay_with_legacy_fallback({"initial_state": state, "moves": [skip]}, strict=True)
