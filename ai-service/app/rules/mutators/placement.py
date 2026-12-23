"""Placement mutator for applying PLACE_RING moves.

This module provides the PlacementMutator class which handles the application
of ring placement moves to game state, delegating to the canonical placement
module for the underlying logic.
"""

from app.models import GameState, Move, MoveType
from app.rules.interfaces import Mutator
from app.rules.placement import apply_place_ring_py

_DEFAULT_APPLY_PLACE_RING = apply_place_ring_py


class PlacementMutator(Mutator):
    """Mutator that applies PLACE_RING moves to game state.

    Delegates to the canonical placement module for ring placement logic,
    mirroring the TypeScript PlacementAggregate pattern. Updates the GameState
    in-place via field-by-field copy from the canonical engine result.
    """

    def apply(self, state: GameState, move: Move) -> None:
        """Apply a PLACE_RING move to ``state`` in-place.

        This mutator delegates core placement semantics to the canonical
        helper layer in ``app.rules.placement``, mirroring the pattern
        used by CaptureMutator:

        - ``apply_place_ring_py`` performs the mutation via
          ``GameEngine.apply_move`` on a working copy of the state.
        - The resulting GameState is then copied back onto ``state`` so
          that DefaultRulesEngine mutator-first orchestration can compare
          against GameEngine.apply_move without duplicating algorithms.

        Timeline bookkeeping (e.g. ``last_move_at``, phase updates,
        move history, hashes) remains the responsibility of the
        orchestrator (``GameEngine.apply_move`` /
        ``DefaultRulesEngine.apply_move``).
        """
        if move.type != MoveType.PLACE_RING:
            return

        # apply_place_ring_py delegates to GameEngine.apply_move, which already
        # treats its input state as immutable and returns a fresh GameState.
        # Avoid a redundant full GameState.model_copy(deep=True) unless patched.
        target_state = (
            state
            if apply_place_ring_py is _DEFAULT_APPLY_PLACE_RING
            else state.model_copy(deep=True)
        )
        outcome = apply_place_ring_py(target_state, move)

        next_state = outcome.next_state
        for field_name in type(state).model_fields:
            setattr(state, field_name, getattr(next_state, field_name))
