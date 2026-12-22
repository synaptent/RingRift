"""Movement mutator for applying stack movement moves.

This module provides the MovementMutator class which handles the application
of movement moves to game state, delegating to GameEngine for the actual
board mutation logic.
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


class MovementMutator(Mutator):
    """Mutator that applies movement moves to game state.

    Delegates to GameEngine._apply_move_stack for the actual board mutation.
    Timeline bookkeeping (move_history, phase transitions) is handled by the
    orchestrating rules engine; this mutator updates board state and last_move_at.
    """

    def apply(self, state: GameState, move: Move) -> None:
        _get_game_engine()._apply_move_stack(state, move)
        state.last_move_at = move.timestamp
