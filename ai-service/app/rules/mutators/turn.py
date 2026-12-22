"""Turn mutator for handling turn and phase transitions.

This module provides the TurnMutator class which handles turn rotation,
phase changes (ring_placement, movement, etc.), and game-over detection,
delegating to GameEngine for the phase state machine updates.
"""

from app.models import GameState, Move
from app.rules.interfaces import Mutator

_GAME_ENGINE = None


def _get_game_engine():
    global _GAME_ENGINE
    if _GAME_ENGINE is None:
        from app.game_engine import GameEngine
        _GAME_ENGINE = GameEngine
    return _GAME_ENGINE


class TurnMutator(Mutator):
    """Mutator that handles turn and phase transitions.

    Delegates to GameEngine._update_phase for phase state machine updates.
    Handles turn rotation, phase changes (ring_placement, movement, etc.),
    and game-over detection.
    """

    def apply(self, state: GameState, move: Move) -> None:
        _get_game_engine()._update_phase(state, move)
