"""Capture mutator for applying capture move semantics.

This module provides the CaptureMutator class which handles the application
of capture moves to game state, delegating to the canonical capture_chain
module for the underlying capture logic.
"""

from app.models import GameState, Move
from app.rules.capture_chain import apply_capture_py
from app.rules.interfaces import Mutator

_DEFAULT_APPLY_CAPTURE = apply_capture_py


class CaptureMutator(Mutator):
    """Mutator that applies capture move semantics to game state.

    Delegates to the canonical capture_chain module for capture logic,
    mirroring the TypeScript CaptureAggregate.applyCapture pattern.
    Updates the GameState in-place with board, player, and field changes.
    """

    def apply(self, state: GameState, move: Move) -> None:
        """
        Delegate capture semantics to the canonical helper layer.

        This mirrors the TS CaptureAggregate.applyCapture path by routing
        through app.rules.capture_chain.apply_capture_py, which in turn
        leverages GameEngine.apply_move for full-state side effects.

        The mutator updates the input ``state`` in-place so that its
        board, players, and other GameState fields match the canonical
        GameEngine.apply_move outcome for the same move.
        """
        # apply_capture_py delegates to GameEngine.apply_move, which already
        # treats its input state as immutable and returns a fresh GameState.
        # Avoid a redundant full GameState.model_copy(deep=True) unless patched.
        target_state = (
            state
            if apply_capture_py is _DEFAULT_APPLY_CAPTURE
            else state.model_copy(deep=True)
        )
        success, next_state, _ = apply_capture_py(target_state, move)
        if not success or next_state is None:
            return

        # Align all GameState fields with the canonical engine result.
        for field_name in type(state).model_fields:
            setattr(state, field_name, getattr(next_state, field_name))
