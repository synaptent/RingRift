"""Capture validator for validating capture moves.

This module provides the CaptureValidator class which validates capture moves
during movement and chain capture phases, delegating geometric validation to
the canonical capture_chain module.
"""

from app.board_manager import BoardManager
from app.models import GamePhase, GameState, Move, MoveType
from app.rules.capture_chain import validate_capture_segment_on_board_py
from app.rules.interfaces import Validator
from app.rules.leave_ring import leaves_legally

_CAPTURE_PHASES = frozenset(
    {
        GamePhase.MOVEMENT,
        GamePhase.CAPTURE,
        GamePhase.CHAIN_CAPTURE,
    }
)


class CaptureValidator(Validator):
    """Validator for capture moves during movement and chain capture phases.

    Validates phase/turn constraints, must-move restrictions, position validity,
    and delegates geometric capture validation to the canonical capture_chain module.
    """

    def validate(self, state: GameState, move: Move) -> bool:
        # 1. Phase Check
        # Captures can happen in MOVEMENT (initial), CAPTURE (chain),
        # or CHAIN_CAPTURE (legacy/canonical)
        if state.current_phase not in _CAPTURE_PHASES:
            return False

        # 2. Turn Check
        if move.player != state.current_player:
            return False

        if not move.from_pos or not move.to or not move.capture_target:
            return False

        # Only a first movement is tied to the stack where we placed a
        # ring. Every subsequent jump starts from the previous landing.
        if state.current_phase == GamePhase.MOVEMENT:
            required = state.must_move_from_stack_key
        elif (
            state.current_phase == GamePhase.CHAIN_CAPTURE and state.chain_capture_state
        ):
            required = state.chain_capture_state.current_position.to_key()
        else:
            last = state.move_history[-1] if state.move_history else None
            if not last or not last.to or last.player != move.player:
                return False
            if state.current_phase == GamePhase.CAPTURE:
                if last.type != MoveType.MOVE_STACK:
                    return False
            elif last.type not in (
                MoveType.OVERTAKING_CAPTURE,
                MoveType.CONTINUE_CAPTURE_SEGMENT,
            ):
                return False
            required = last.to.to_key()
        if required and not BoardManager.matches_position_key(move.from_pos, required, state.board.type):
            return False

        # 4. Core Validation
        # Delegate to the canonical capture-chain helper that implements the
        # full geometry and rules check, mirroring TS
        # core.validateCaptureSegmentOnBoard semantics.
        return leaves_legally(state, move) and validate_capture_segment_on_board_py(
            state.board.type,
            move.from_pos,
            move.capture_target,
            move.to,
            move.player,
            state.board,
        )
